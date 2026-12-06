// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

//! Checkpoints stream one row at a time and replace storage only after full validation.

use super::{Partition, Service};
use crate::{
    Result,
    buffers::Frame,
    protocol::{Field, Request},
    simple_storage::SimpleStorage,
};
use rmpv::Value;
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::File,
    io::{BufRead, BufReader, BufWriter, Read, Write},
    sync::{Arc, RwLock},
};

const HEADER: &[u8] = b"TQ-DATA\x01";

#[derive(Deserialize, Serialize)]
struct StoredRow {
    partition: String,
    key: String,
    tags: Value,
    unfinalized: BTreeSet<String>,
    fields: Vec<Field>,
    payload: Vec<Vec<u8>>,
}

impl Service {
    pub(super) fn save_checkpoint(&self, path: &str) -> Result<()> {
        let partitions = self.partitions.read().map_err(|e| e.to_string())?;
        let states = partitions
            .iter()
            .map(|(name, state)| {
                state
                    .read()
                    .map(|state| (name, state))
                    .map_err(|e| e.to_string())
            })
            .collect::<Result<Vec<_>>>()?;
        let mut file = BufWriter::new(File::create(path).map_err(|e| e.to_string())?);
        file.write_all(HEADER).map_err(|e| e.to_string())?;
        let count: usize = states
            .iter()
            .map(|(_, state)| state.storage_index.rows.len())
            .sum();
        let capacity = *self.capacity.read().map_err(|e| e.to_string())?;
        rmp_serde::encode::write_named(&mut file, &(capacity, count)).map_err(|e| e.to_string())?;
        for (name, state) in &states {
            for (key, row) in &state.storage_index.rows {
                let mut fields = Vec::new();
                let mut payload = Vec::new();
                for field in &row.fields {
                    let (kind, dtype) = &row.schema[field];
                    let (layout, bytes) =
                        state
                            .storage
                            .get(&[row.id], field, kind, dtype, usize::MAX, None)?;
                    fields.push(layout);
                    payload.push(bytes.into_owned());
                }
                let record = StoredRow {
                    partition: (*name).clone(),
                    key: key.clone(),
                    tags: row.tags.clone(),
                    unfinalized: row.unfinalized.clone(),
                    fields,
                    payload,
                };
                rmp_serde::encode::write_named(&mut file, &record).map_err(|e| e.to_string())?;
            }
        }
        file.flush().map_err(|e| e.to_string())?;
        file.get_ref().sync_all().map_err(|e| e.to_string())
    }

    pub(super) fn load_checkpoint(&self, path: &str) -> Result<Option<usize>> {
        let mut file = BufReader::new(File::open(path).map_err(|e| e.to_string())?);
        let mut header = [0; HEADER.len()];
        file.read_exact(&mut header).map_err(|e| e.to_string())?;
        if header != HEADER {
            return Err("unsupported Rust storage checkpoint".into());
        }
        let (capacity, count): (Option<usize>, usize) =
            rmp_serde::from_read(&mut file).map_err(|e| e.to_string())?;
        let mut partitions: BTreeMap<String, Partition> = BTreeMap::new();
        for _ in 0..count {
            let row: StoredRow = rmp_serde::from_read(&mut file).map_err(|e| e.to_string())?;
            let state = partitions.entry(row.partition.clone()).or_default();
            if state.storage_index.rows.contains_key(&row.key) {
                return Err("duplicate checkpoint row".into());
            }
            let request = Request {
                version: crate::protocol::VERSION,
                op: "put".into(),
                partition: row.partition,
                keys: vec![row.key.clone()],
                fields: row.fields,
                tags: Some(vec![row.tags]),
                finalize: true,
                ..Default::default()
            };
            SimpleStorage::validate(&request, &row.payload)?;
            state.storage_index.validate_put(&request)?;
            let ids = state.storage_index.publish(&request);
            state.storage.put(
                &ids,
                &request.fields,
                row.payload.into_iter().map(Frame::from).collect(),
            );
            let restored = state.storage_index.rows.get_mut(&row.key).unwrap();
            if !row.unfinalized.is_subset(&restored.fields) {
                return Err("invalid checkpoint readiness".into());
            }
            restored.unfinalized = row.unfinalized;
        }
        if !file.fill_buf().map_err(|e| e.to_string())?.is_empty() {
            return Err("trailing checkpoint bytes".into());
        }
        *self.partitions.write().map_err(|e| e.to_string())? = partitions
            .into_iter()
            .map(|(name, state)| (name, Arc::new(RwLock::new(state))))
            .collect();
        Ok(capacity)
    }
}
