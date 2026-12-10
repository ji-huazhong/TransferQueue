// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

use crate::{
    Result,
    buffers::{BufferPool, Frame},
    protocol::{self, Packet, Request, Response, ResponsePacket},
    simple_storage::{ColumnReadLease, SimpleStorage, StorageUsage},
    storage_index::StorageIndex,
};
use rmpv::Value;
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{Arc, RwLock},
};

// A prepared read is a snapshot of source ownership, not a packed response.
// Keeping this distinct lets transport consume ranges without duplicating the
// storage_index's ready-field, schema and row-order validation.
pub(crate) enum PreparedReply {
    Packet(ResponsePacket),
    Ready(ResponsePacket),
    Read {
        request: Box<Request>,
        columns: Vec<ColumnReadLease>,
    },
    #[cfg_attr(not(feature = "ucx"), allow(dead_code))]
    Snapshot {
        request: Box<Request>,
        snapshot: Arc<crate::read_snapshot::Snapshot>,
    },
}

impl From<ResponsePacket> for PreparedReply {
    fn from(packet: ResponsePacket) -> Self {
        Self::Packet(packet)
    }
}

impl PreparedReply {
    pub(crate) fn into_frames(self, buffers: Option<&BufferPool>) -> Result<ResponsePacket> {
        let (mut request, columns) = match self {
            Self::Packet(packet) | Self::Ready(packet) => return Ok(packet),
            Self::Read { request, columns } => (request, columns),
            Self::Snapshot { .. } => {
                return Err("snapshot requires negotiated RMA transport".into());
            }
        };
        if request.op.starts_with("get_rma") {
            return Err("direct RMA request requires a negotiated UCX RMA connection".into());
        }
        let mut response = Response {
            keys: request.keys.clone(),
            ..Default::default()
        };
        let mut data = Vec::with_capacity(columns.len());
        for column in columns {
            let (field, bytes) = column.into_frame(buffers);
            response.fields.push(field);
            data.push(bytes);
        }
        if request.callback.is_some() {
            request.fields = response.fields;
            let private = data.into_iter().map(Frame::into_owned).collect();
            let (fields, parsed) = crate::python::parse_values(&request, private, true)?;
            response.fields = fields;
            data = parsed.into_iter().map(Into::into).collect();
        }
        if request.compact_fields {
            response.compact();
        }
        let packet = protocol::reply(response, data);
        protocol::validate_packet(&packet)?;
        Ok(packet)
    }
}

mod checkpoint;
mod metrics;

#[derive(Default)]
struct Partition {
    storage_index: StorageIndex,
    storage: SimpleStorage,
    capacity: Option<usize>,
}

#[derive(Default)]
pub struct Service {
    partitions: RwLock<BTreeMap<String, Arc<RwLock<Partition>>>>,
    metrics: std::sync::Mutex<metrics::Metrics>,
    pub(crate) read_snapshots: Arc<crate::read_snapshot::Registry>,
    #[cfg(test)]
    pub(crate) column_groups: std::sync::OnceLock<bounded_column_put_probe::wire::Registry>,
}

impl Service {
    fn stats(&self, selected: &str) -> Result<Value> {
        let partitions = self.partitions.read().map_err(|e| e.to_string())?;
        let mut keys = 0;
        let mut unfinalized_fields = 0;
        let mut storage = StorageUsage::default();
        for (name, partition) in partitions.iter() {
            if !selected.is_empty() && name != selected {
                continue;
            }
            let state = partition.read().map_err(|e| e.to_string())?;
            keys += state.storage_index.rows.len();
            unfinalized_fields += state
                .storage_index
                .rows
                .values()
                .map(|row| row.unfinalized.len())
                .sum::<usize>();
            let usage = state.storage.usage();
            storage.fields += usage.fields;
            storage.logical_payload_bytes += usage.logical_payload_bytes;
            storage.retained_payload_bytes += usage.retained_payload_bytes;
            storage.slabs += usage.slabs;
        }
        Ok(protocol::map([
            ("partitions".into(), partitions.len().into()),
            (
                "requests".into(),
                self.metrics
                    .lock()
                    .map_err(|e| e.to_string())?
                    .snapshot(selected),
            ),
            ("keys".into(), keys.into()),
            (
                "active_read_snapshots".into(),
                self.read_snapshots.count()?.into(),
            ),
            ("unfinalized_fields".into(), unfinalized_fields.into()),
            ("fields".into(), storage.fields.into()),
            (
                "logical_payload_bytes".into(),
                storage.logical_payload_bytes.into(),
            ),
            (
                "retained_payload_bytes".into(),
                storage.retained_payload_bytes.into(),
            ),
            ("slabs".into(), storage.slabs.into()),
        ]))
    }

    pub fn handle(&self, packet: Packet, buffers: Option<&BufferPool>) -> ResponsePacket {
        self.handle_frames(packet.into_iter().map(Frame::from).collect(), buffers)
    }

    pub fn handle_frames(
        &self,
        packet: ResponsePacket,
        buffers: Option<&BufferPool>,
    ) -> ResponsePacket {
        let request_metrics = self.request_metrics(&packet);
        let _context = packet
            .first()
            .and_then(|header| crate::trace::packet_context(header))
            .map(crate::trace::enter);
        let handling = crate::trace::Span::new(
            "server.handle",
            packet.iter().skip(1).map(|b| b.len() as u64).sum(),
        );
        let result = self
            .prepare_frames(packet)
            .and_then(|reply| reply.into_frames(buffers).map_err(Into::into));
        request_metrics.finish(&result);
        handling.finish(i32::from(result.is_err()));
        match result {
            Ok(packet) => packet,
            Err(error) => protocol::error(error),
        }
    }

    pub(crate) fn prepare_frames(
        &self,
        packet: ResponsePacket,
    ) -> std::result::Result<PreparedReply, protocol::Rejection> {
        self.prepare_transport_frames(packet, false)
    }

    pub(crate) fn prepare_transport_frames(
        &self,
        mut packet: ResponsePacket,
        rma: bool,
    ) -> std::result::Result<PreparedReply, protocol::Rejection> {
        let parse = crate::trace::Span::new("server.parse_validate", 0);
        protocol::validate_packet(&packet)?;
        #[cfg(test)]
        if let Some(result) = bounded_column_put_probe::wire::handle(self, &mut packet) {
            return result.map_err(Into::into);
        }
        let request: Request =
            rmp_serde::from_slice(&packet.remove(0)).map_err(|e| e.to_string())?;
        if request.version != protocol::VERSION {
            return Err("unsupported protocol version".into());
        }
        if !matches!(request.op.as_str(), "put" | "update") && !packet.is_empty() {
            return Err("unexpected payload".into());
        }
        parse.finish(0);
        if request.op.starts_with("get_rma") {
            if !rma || request.callback.is_some() || !request.fields.is_empty() {
                return Err("direct RMA requires a negotiated ordinary GET".into());
            }
            if request.op == "get_rma_column" {
                let snapshot = self.read_snapshots.get(&request)?;
                return Ok(PreparedReply::Snapshot {
                    request: Box::new(request),
                    snapshot,
                });
            }
            if request.op == "get_rma_batch" {
                let columns = self.read_snapshots.compose(&request)?;
                return Ok(PreparedReply::Read {
                    request: Box::new(request),
                    columns,
                });
            }
            if request.op == "get_rma_release" {
                self.read_snapshots.release(&request)?;
                return Ok(protocol::reply(Response::default(), vec![]).into());
            }
        }
        self.dispatch(request, packet)
    }

    fn dispatch(
        &self,
        mut request: Request,
        mut payload: ResponsePacket,
    ) -> std::result::Result<PreparedReply, protocol::Rejection> {
        match request.op.as_str() {
            "configure" => {
                let mut partitions = self.partitions.write().map_err(|e| e.to_string())?;
                let mut state = partitions
                    .entry(request.partition.clone())
                    .or_default()
                    .write()
                    .map_err(|e| e.to_string())?;
                if !state.storage_index.rows.is_empty() {
                    return Err("storage capacity must be configured before the first write".into());
                }
                state.capacity = request.capacity;
                return Ok(protocol::reply(Response::default(), vec![]).into());
            }
            "save" | "load" | "validate_checkpoint" => {
                let path = request
                    .path
                    .as_deref()
                    .ok_or("checkpoint path is required")?;
                let capacity = if request.op == "save" {
                    self.save_checkpoint(&request.partition, path)?
                } else {
                    self.load_checkpoint(
                        &request.partition,
                        path,
                        request.op == "validate_checkpoint",
                    )?
                };
                return Ok(protocol::reply(
                    Response {
                        data: capacity.map_or(Value::Nil, Value::from),
                        ..Default::default()
                    },
                    vec![],
                )
                .into());
            }
            _ => {}
        }
        if request.op == "stats" {
            return Ok(protocol::reply(
                Response {
                    data: Value::Array(vec![self.stats(&request.partition)?]),
                    ..Default::default()
                },
                vec![],
            )
            .into());
        }
        if request.op == "ping" {
            let packet = protocol::reply(
                Response {
                    data: Value::from(protocol::VERSION),
                    ..Default::default()
                },
                vec![],
            );
            return Ok(if request.prepare_transport {
                PreparedReply::Ready(packet)
            } else {
                packet.into()
            });
        }
        if request.op == "list" {
            let partitions = self.partitions.read().map_err(|e| e.to_string())?;
            let mut result = vec![];
            for (name, partition) in partitions.iter() {
                if !request.partition.is_empty() && &request.partition != name {
                    continue;
                }
                let partition = partition.read().map_err(|e| e.to_string())?;
                result.push((
                    name.clone(),
                    protocol::map(
                        partition
                            .storage_index
                            .rows
                            .iter()
                            .map(|(key, row)| (key.clone(), row.tags.clone())),
                    ),
                ));
            }
            return Ok(protocol::reply(
                Response {
                    data: protocol::map(result),
                    ..Default::default()
                },
                vec![],
            )
            .into());
        }
        if request.partition.is_empty() || request.keys.is_empty() {
            return Err("partition and keys must be nonempty".into());
        }
        if request.keys.iter().any(String::is_empty) {
            return Err("keys must be nonempty strings".into());
        }
        let mut partition = self
            .partitions
            .read()
            .map_err(|e| e.to_string())?
            .get(&request.partition)
            .cloned();
        if matches!(request.op.as_str(), "put" | "update") {
            if let Some(held) = &request.held
                && (held.len() != request.fields.len()
                    || request.fields.iter().any(|field| {
                        held.get(&field.name)
                            .is_none_or(|rows| rows.len() != request.keys.len())
                    }))
            {
                return Err("held must describe every update field and row".into());
            }
            SimpleStorage::validate(&request, &payload)?;
            StorageIndex::default().validate_put(&request)?;
            if request.op == "put" && request.callback.is_some() {
                let (fields, bytes) = crate::python::parse_values(
                    &request,
                    payload.into_iter().map(Frame::into_owned).collect(),
                    false,
                )?;
                request.fields = fields;
                payload = bytes.into_iter().map(Frame::from).collect();
                SimpleStorage::validate(&request, &payload)?;
                protocol::validate_request_payload(&request, &payload)?;
            }
            if partition.is_none() {
                partition = Some(
                    self.partitions
                        .write()
                        .map_err(|e| e.to_string())?
                        .entry(request.partition.clone())
                        .or_default()
                        .clone(),
                );
            }
            let lock_wait = crate::trace::Span::new("server.write_lock_wait", 0);
            let mut state = partition
                .as_ref()
                .unwrap()
                .write()
                .map_err(|e| e.to_string())?;
            lock_wait.finish(0);
            let _lock_hold = crate::trace::Span::new("server.write_lock_hold", 0);
            if let Some(capacity) = state.capacity {
                let added = request
                    .keys
                    .iter()
                    .filter(|key| !state.storage_index.rows.contains_key(*key))
                    .collect::<BTreeSet<_>>()
                    .len();
                if state.storage_index.rows.len().saturating_add(added) > capacity {
                    return Err("Storage capacity exceeded".into());
                }
            }
            if request.op == "update" {
                let Some(Value::Binary(callback)) = &request.callback else {
                    return Err("update requires a serialized merge callback".into());
                };
                let mut previous_fields = vec![];
                let mut previous_payload = vec![];
                let mut held = vec![];
                let mut remaining = protocol::MAX_BYTES;
                for field in &request.fields {
                    let rows: Vec<_> = request
                        .keys
                        .iter()
                        .enumerate()
                        .map(|(position, key)| {
                            let row = state
                                .storage_index
                                .rows
                                .get(key)
                                .filter(|row| row.schema.contains_key(&field.name));
                            match request
                                .held
                                .as_ref()
                                .map(|held| held[&field.name][position])
                            {
                                Some(false) => Ok(None),
                                Some(true) if row.is_none() => Err(format!(
                                    "held field does not exist: {} at {key}",
                                    field.name
                                )),
                                _ => Ok(row),
                            }
                        })
                        .collect::<Result<_>>()?;
                    let ids: Vec<_> = rows
                        .iter()
                        .filter_map(|row| row.map(|row| row.id))
                        .collect();
                    held.push(rows.iter().map(|row| row.is_some()).collect());
                    let (kind, dtype) = rows
                        .iter()
                        .flatten()
                        .next()
                        .and_then(|row| row.schema.get(&field.name))
                        .map(|(kind, dtype)| (kind.as_str(), dtype.as_str()))
                        .unwrap_or((&field.kind, &field.dtype));
                    let (layout, bytes) =
                        state
                            .storage
                            .get(&ids, &field.name, kind, dtype, remaining, None)?;
                    remaining -= bytes.len();
                    previous_fields.push(layout);
                    previous_payload.push(bytes.into_owned());
                }
                let (fields, bytes) = crate::python::merge_values(
                    callback,
                    &request.fields,
                    payload.into_iter().map(Frame::into_owned).collect(),
                    &previous_fields,
                    previous_payload,
                    held,
                )?;
                request.fields = fields;
                payload = bytes.into_iter().map(Frame::from).collect();
                SimpleStorage::validate(&request, &payload)?;
                protocol::validate_request_payload(&request, &payload)?;
            }
            state.storage_index.validate_put(&request)?;
            // One partition lock publishes metadata and payload together. No network I/O holds it.
            let publish = crate::trace::Span::new("storage_index.publish", 0);
            let ids = state.storage_index.publish(&request);
            publish.finish(0);
            state.storage.put(&ids, &request.fields, payload);
            let names: BTreeSet<_> = request
                .keys
                .iter()
                .flat_map(|key| state.storage_index.rows[key].schema.keys().cloned())
                .collect();
            return Ok(protocol::reply(
                Response {
                    keys: request.keys.clone(),
                    tags: request
                        .keys
                        .iter()
                        .map(|key| state.storage_index.rows[key].tags.clone())
                        .collect(),
                    data: protocol::strings(names),
                    fields: request.fields.clone(),
                    ..Default::default()
                },
                vec![],
            )
            .into());
        }
        let Some(partition) = partition else {
            return match request.op.as_str() {
                "exists" | "clear" => Ok(protocol::reply(
                    Response {
                        data: protocol::map([]),
                        ..Default::default()
                    },
                    vec![],
                )
                .into()),
                _ => Err(protocol::Rejection::new(
                    protocol::ErrorCode::MissingData,
                    "partition does not exist",
                )),
            };
        };
        if request.op == "clear" {
            let mut state = partition.write().map_err(|e| e.to_string())?;
            for key in &request.keys {
                if let Some(row) = state.storage_index.rows.get(key) {
                    let id = row.id;
                    // The storage_index already owns the row's field membership.
                    // Avoid scanning unrelated storage columns for a full clear.
                    let fields = request
                        .select_fields
                        .clone()
                        .unwrap_or_else(|| row.schema.keys().cloned().collect());
                    state.storage.clear(id, &Some(fields));
                    if let Some(fields) = &request.select_fields {
                        let row = state.storage_index.rows.get_mut(key).unwrap();
                        for field in fields {
                            Arc::make_mut(&mut row.schema).remove(field);
                            row.unfinalized.remove(field);
                        }
                    } else {
                        state.storage_index.rows.remove(key);
                    }
                }
            }
            return Ok(protocol::reply(Response::default(), vec![]).into());
        }
        let lock_wait = crate::trace::Span::new("server.read_lock_wait", 0);
        let state = partition.read().map_err(|e| e.to_string())?;
        lock_wait.finish(0);
        let lock_hold = crate::trace::Span::new("server.read_lock_hold", 0);
        if request.op == "exists" {
            return Ok(protocol::reply(
                Response {
                    data: protocol::map(request.keys.iter().filter_map(|key| {
                        state.storage_index.rows.get(key).map(|row| {
                            (
                                key.clone(),
                                protocol::strings(
                                    row.schema
                                        .keys()
                                        .filter(|name| !row.unfinalized.contains(*name))
                                        .cloned(),
                                ),
                            )
                        })
                    })),
                    ..Default::default()
                },
                vec![],
            )
            .into());
        }
        let lookup = crate::trace::Span::new("storage_index.lookup", 0);
        let rows = request
            .keys
            .iter()
            .map(|key| {
                state.storage_index.rows.get(key).ok_or_else(|| {
                    protocol::Rejection::new(
                        protocol::ErrorCode::MissingData,
                        format!("key does not exist: {key}"),
                    )
                })
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        lookup.finish(0);
        if request.op == "get_rows" {
            let names = request
                .select_fields
                .as_ref()
                .ok_or("get_rows requires fields")?;
            let mut remaining = protocol::MAX_BYTES;
            let mut snapshots = Vec::with_capacity(rows.len());
            for row in &rows {
                let mut columns = Vec::with_capacity(names.len());
                for name in names {
                    let (kind, dtype) = row.schema.get(name).ok_or_else(|| {
                        protocol::Rejection::new(
                            protocol::ErrorCode::MissingData,
                            format!("field does not exist: {name}"),
                        )
                    })?;
                    if row.unfinalized.contains(name) {
                        return Err(protocol::Rejection::new(
                            protocol::ErrorCode::MissingData,
                            format!("field does not exist: {name}"),
                        ));
                    }
                    let column =
                        state
                            .storage
                            .read_lease(&[row.id], name, kind, dtype, remaining)?;
                    remaining -= column.payload_bytes;
                    columns.push(column);
                }
                snapshots.push(columns);
            }
            drop(state);
            lock_hold.finish(0);
            let payload = crate::python::read_rows(&request, snapshots)?;
            let packet = protocol::reply(
                Response {
                    keys: request.keys,
                    ..Default::default()
                },
                vec![payload.into()],
            );
            protocol::validate_packet(&packet)?;
            return Ok(packet.into());
        }
        match request.op.as_str() {
            "describe" => Ok(protocol::reply(
                Response {
                    data: protocol::map(request.keys.iter().zip(&rows).map(|(key, row)| {
                        (
                            key.clone(),
                            protocol::map([
                                (
                                    "fields".into(),
                                    protocol::strings(row.schema.keys().cloned()),
                                ),
                                (
                                    "unfinalized".into(),
                                    protocol::strings(row.unfinalized.iter().cloned()),
                                ),
                                ("links".into(), protocol::map([])),
                            ]),
                        )
                    })),
                    ..Default::default()
                },
                vec![],
            )
            .into()),
            "get" | "get_rma" | "get_rma_begin" | "layout" => {
                let names: BTreeSet<String> = match &request.select_fields {
                    Some(fields) => fields.iter().cloned().collect(),
                    // Test each candidate name in place. Rebuilding an owned
                    // set for every row needlessly clones dense field names.
                    None => rows[0]
                        .schema
                        .keys()
                        .filter(|name| {
                            rows.iter().all(|row| {
                                row.schema.contains_key(*name) && !row.unfinalized.contains(*name)
                            })
                        })
                        .cloned()
                        .collect(),
                };
                if names.is_empty() {
                    return Err("no common ready fields".into());
                }
                let ids: Vec<_> = rows.iter().map(|row| row.id).collect();
                let mut response = Response {
                    keys: request.keys.clone(),
                    ..Default::default()
                };
                let mut columns = vec![];
                // RMA transfers ranges separately; only descriptors are a packet.
                let mut remaining = if request.op.starts_with("get_rma") {
                    usize::MAX
                } else {
                    protocol::MAX_BYTES
                };
                for name in names {
                    if request.select_fields.is_some()
                        && rows.iter().any(|row| {
                            !row.schema.contains_key(&name) || row.unfinalized.contains(&name)
                        })
                    {
                        return Err(protocol::Rejection::new(
                            protocol::ErrorCode::MissingData,
                            format!("field does not exist: {name}"),
                        ));
                    }
                    let schema = &rows[0].schema[&name];
                    let (kind, dtype) = schema;
                    if rows.iter().any(|row| row.schema.get(&name) != Some(schema)) {
                        return Err(protocol::Rejection::new(
                            protocol::ErrorCode::IncompatibleLayout,
                            format!("incompatible row types for field {name}"),
                        ));
                    }
                    if request.op == "layout" {
                        response
                            .fields
                            .push(state.storage.layout(&ids, &name, kind, dtype)?);
                        continue;
                    }
                    let column = state
                        .storage
                        .read_lease(&ids, &name, kind, dtype, remaining)?;
                    remaining -= column.payload_bytes;
                    columns.push(column);
                }
                if request.op == "layout" {
                    response.read_groups = state.storage.read_groups(&ids, &response.fields)?;
                }
                drop(state);
                lock_hold.finish(0);
                if request.op != "layout" {
                    // All columns were captured under one lock. Packing, Python
                    // callbacks and later transport work must not hold it.
                    return Ok(PreparedReply::Read {
                        request: Box::new(request),
                        columns,
                    });
                }
                if request.compact_fields {
                    response.compact();
                }
                let packet = protocol::reply(response, vec![]);
                protocol::validate_packet(&packet)?;
                Ok(packet.into())
            }
            _ => Err(format!("unsupported operation: {}", request.op).into()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::Field;

    fn request(op: &str, keys: &[&str]) -> Request {
        serde_json::from_value(serde_json::json!({
            "version": protocol::VERSION, "op": op, "partition": "p", "keys": keys
        }))
        .unwrap()
    }

    fn fields(rows: usize) -> Vec<Field> {
        ["a", "b"]
            .iter()
            .map(|name| Field {
                name: (*name).into(),
                kind: "tensor".into(),
                dtype: "uint8".into(),
                shapes: vec![vec![2]; rows].into(),
                sizes: vec![2; rows].into(),
            })
            .collect()
    }

    fn put(service: &Service, value: u8) {
        let mut put = request("put", &["x", "y"]);
        put.fields = fields(2);
        let slab = vec![value; 8];
        service
            .dispatch(put, Frame::split_payload(slab, &[4, 4]).unwrap())
            .unwrap();
    }

    #[test]
    fn readiness_preserves_ping_response_and_leaves_preparation_to_transport() {
        let service = Service::default();
        for prepare_transport in [false, true] {
            let mut ping = request("ping", &[]);
            ping.prepare_transport = prepare_transport;
            let reply = service.dispatch(ping, vec![]).unwrap();
            assert_eq!(matches!(reply, PreparedReply::Ready(_)), prepare_transport);
            let packet = reply.into_frames(None).unwrap();
            assert_eq!(packet.len(), 1);
            let response: Response = rmp_serde::from_slice(&packet[0]).unwrap();
            assert_eq!(response.data.as_u64(), Some(protocol::VERSION as u64));
            assert!(response.error.is_none());
        }
        assert!(service.partitions.read().unwrap().is_empty());
    }

    #[test]
    fn prepared_get_retains_shared_multicolumn_sources_without_holding_partition_lock() {
        let service = Service::default();
        put(&service, 7);
        let prepared = service
            .dispatch(request("get", &["y", "x", "y"]), vec![])
            .unwrap();
        let PreparedReply::Read { columns, .. } = &prepared else {
            panic!("GET packed before return")
        };
        let Frame::Shared {
            owner: first,
            range,
            ..
        } = &columns[0].ranges[0]
        else {
            panic!("source copied")
        };
        assert_eq!(range, &(2..4));
        let Frame::Shared {
            owner: second,
            range,
            ..
        } = &columns[1].ranges[0]
        else {
            panic!("source copied")
        };
        assert_eq!(range, &(6..8));
        assert!(Arc::ptr_eq(first, second));
        let old = Arc::downgrade(first);
        let partition = service.partitions.read().unwrap()["p"].clone();
        // This would fail if preparation retained a read lock for packing or I/O.
        assert!(partition.try_write().is_ok());
        put(&service, 9);
        service
            .dispatch(request("clear", &["x", "y"]), vec![])
            .unwrap();
        drop(service);
        assert!(old.upgrade().is_some());
        let packet = prepared.into_frames(None).unwrap();
        let response: Response = rmp_serde::from_slice(&packet[0]).unwrap();
        assert_eq!(response.keys, ["y", "x", "y"]);
        assert_eq!(response.fields.len(), 2);
        for frame in packet.iter().skip(1) {
            assert_eq!(frame.as_ref(), &[7; 6]);
        }
        assert!(old.upgrade().is_none());
    }

    #[test]
    fn every_column_of_a_prepared_read_comes_from_the_same_partition_snapshot() {
        let service = Arc::new(Service::default());
        put(&service, 0);
        std::thread::scope(|scope| {
            let writer = Arc::clone(&service);
            scope.spawn(move || {
                for value in 1..=100 {
                    put(&writer, value);
                }
            });
            for _ in 0..100 {
                let prepared = service
                    .dispatch(request("get", &["y", "x"]), vec![])
                    .unwrap();
                std::thread::yield_now();
                let packet = prepared.into_frames(None).unwrap();
                assert_eq!(packet[1].as_ref(), packet[2].as_ref());
                assert!(packet[1].iter().all(|&b| b == packet[1][0]));
            }
        });
    }

    #[test]
    fn source_snapshot_preserves_versions_and_releases_on_origin_session_drop() {
        let service = Service::default();
        put(&service, 7);
        let PreparedReply::Read {
            request: begin,
            columns,
        } = service
            .dispatch(request("get_rma_begin", &["y", "x", "y"]), vec![])
            .unwrap()
        else {
            panic!("expected source snapshot")
        };
        let mut session = crate::read_snapshot::Session::new(Arc::clone(&service.read_snapshots));
        let reply = session.begin(begin, columns).unwrap();
        let response: Response = rmp_serde::from_slice(&reply[0]).unwrap();
        let mut read = request("get_rma_column", &["y", "x", "y"]);
        read.read_lease = Some(response.data.as_str().unwrap().into());
        read.select_fields = Some(vec!["b".into(), "a".into()]);
        let snapshot = service.read_snapshots.get(&read).unwrap();
        assert_eq!(service.read_snapshots.count().unwrap(), 1);
        put(&service, 9);
        service
            .dispatch(request("clear", &["x", "y"]), vec![])
            .unwrap();
        for column in snapshot.select(&read).unwrap() {
            assert_eq!(column.payload_bytes, 6);
            assert!(column.ranges.iter().flat_map(|f| f.iter()).all(|&b| b == 7));
        }
        for rows in [0..1, 1..3, 2..3] {
            let mut part = read.clone();
            part.keys = read.keys[rows.clone()].to_vec();
            part.read_rows = Some(rows.clone());
            let selected = service.read_snapshots.get(&part).unwrap();
            for column in selected.select(&part).unwrap() {
                let sliced = column.slice(rows.clone()).unwrap();
                assert_eq!(sliced.payload_bytes, 2 * rows.len());
                assert!(
                    sliced
                        .ranges
                        .iter()
                        .flat_map(|frame| frame.iter())
                        .all(|&b| b == 7)
                );
            }
            part.keys[0] = "wrong".into();
            assert!(service.read_snapshots.get(&part).is_err());
        }
        for rows in [0..0, 0..4, 4..5] {
            let mut part = read.clone();
            part.read_rows = Some(rows);
            assert!(service.read_snapshots.get(&part).is_err());
        }
        let mut bad = read.clone();
        bad.keys.reverse();
        bad.keys.pop();
        assert!(service.read_snapshots.get(&bad).is_err());
        bad = read.clone();
        bad.partition = "other".into();
        assert!(service.read_snapshots.get(&bad).is_err());
        assert!(service.read_snapshots.release(&bad).is_err());
        bad = read.clone();
        bad.select_fields = Some(vec!["a".into(), "a".into()]);
        assert!(service.read_snapshots.get(&bad).is_err());
        drop(session);
        assert_eq!(service.read_snapshots.count().unwrap(), 0);
        assert!(service.read_snapshots.get(&read).is_err());
        // A child already exporting retains its own immutable ownership.
        assert_eq!(snapshot.select(&read).unwrap()[0].payload_bytes, 6);
        service.read_snapshots.release(&read).unwrap();
        service.read_snapshots.release(&read).unwrap();
    }

    #[test]
    fn source_snapshots_require_negotiated_transport() {
        let service = Service::default();
        put(&service, 7);
        let begin = request("get_rma_begin", &["x"]);
        let header = rmp_serde::to_vec_named(&begin).unwrap();
        assert!(service.prepare_frames(vec![header.into()]).is_err());
        assert_eq!(service.read_snapshots.count().unwrap(), 0);
    }

    #[test]
    fn composed_snapshot_rejects_invalid_mappings_and_retains_original_values() {
        let service = Service::default();
        put(&service, 7);
        let PreparedReply::Read {
            request: begin,
            columns,
        } = service
            .dispatch(request("get_rma_begin", &["x", "y", "x"]), vec![])
            .unwrap()
        else {
            panic!("expected snapshot")
        };
        let mut session = crate::read_snapshot::Session::new(Arc::clone(&service.read_snapshots));
        let reply = session.begin(begin, columns).unwrap();
        let response: Response = rmp_serde::from_slice(&reply[0]).unwrap();
        let mut read = request("get_rma_batch", &["x", "x", "y"]);
        read.select_fields = Some(vec!["b".into(), "a".into()]);
        read.read_sources = vec![crate::protocol::ReadSource {
            token: response.data.as_str().unwrap().into(),
            partition: "p".into(),
            rows: vec![2, 0, 1],
            positions: vec![0, 1, 2],
        }];
        put(&service, 9);
        service
            .dispatch(request("clear", &["x", "y"]), vec![])
            .unwrap();
        let retained = service.read_snapshots.compose(&read).unwrap();
        assert_eq!(retained[0].field.name, "b");
        for case in 0..9 {
            let mut bad = read.clone();
            match case {
                0 => bad.read_sources[0].partition = "other".into(),
                1 => bad.read_sources[0].rows[0] = 3,
                2 => bad.read_sources[0].positions[0] = 3,
                3 => bad.read_sources[0].positions[0] = 1,
                4 => {
                    bad.read_sources[0].positions.pop();
                }
                5 => bad.keys[0] = "wrong".into(),
                6 => bad.select_fields = Some(vec!["a".into(), "a".into()]),
                7 => bad.select_fields = Some(vec!["missing".into()]),
                _ => bad.read_sources[0].token = "released".into(),
            }
            assert!(service.read_snapshots.compose(&bad).is_err(), "case {case}");
        }
        drop(session);
        assert!(service.read_snapshots.compose(&read).is_err());
        for column in retained {
            assert_eq!(column.payload_bytes, 6);
            assert!(
                column
                    .ranges
                    .iter()
                    .flat_map(|frame| frame.iter())
                    .all(|&byte| byte == 7)
            );
        }
    }

    #[test]
    fn prepared_reads_preserve_ready_field_checks_projection_and_compact_layout() {
        let service = Service::default();
        put(&service, 3);
        let mut hidden = request("put", &["x"]);
        hidden.fields = vec![fields(1).remove(1)];
        hidden.finalize = false;
        service.dispatch(hidden, vec![vec![8, 8].into()]).unwrap();
        let mut get = request("get", &["x", "y"]);
        get.select_fields = Some(vec!["b".into()]);
        assert!(service.dispatch(get.clone(), vec![]).is_err());
        let mut reordered = request("get_rma_begin", &["y", "x", "y"]);
        reordered.select_fields = None;
        let PreparedReply::Read { columns, .. } = service.dispatch(reordered, vec![]).unwrap()
        else {
            panic!("expected read snapshot")
        };
        assert_eq!(columns.len(), 1);
        assert_eq!(columns[0].field.name, "a");
        assert_eq!(columns[0].payload_bytes, 6);
        get.select_fields = None;
        get.compact_fields = true;
        let packet = service
            .dispatch(get, vec![])
            .unwrap()
            .into_frames(None)
            .unwrap();
        let mut response: Response = rmp_serde::from_slice(&packet[0]).unwrap();
        assert!(response.fields.is_empty());
        assert_eq!(response.columns.len(), 1);
        response.expand(2).unwrap();
        assert_eq!(response.fields[0].name, "a");
        assert_eq!(packet[1].as_ref(), &[3; 4]);
        let mut bad = request("get", &["x", "y"]);
        bad.select_fields = Some(vec!["a".into(), "missing".into()]);
        assert!(service.dispatch(bad, vec![]).is_err());
        let partition = service.partitions.read().unwrap()["p"].clone();
        assert!(partition.try_write().is_ok());
    }
}

#[cfg(test)]
mod bounded_column_put_probe {
    include!("../scripts/diagnostics/bounded_column_put.rs");
}

#[cfg(test)]
impl Service {
    pub(crate) fn expire_column_groups(&self) {
        if let Some(groups) = self.column_groups.get() {
            groups.expire(std::time::Instant::now());
        }
    }
}
