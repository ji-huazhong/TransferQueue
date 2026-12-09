// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

use crate::{
    Result,
    buffers::{BufferPool, Frame},
    client,
    copy_executor::CopyPlan,
    protocol::{self, Field, Packet, Request, Response},
    simple_storage::SimpleStorage,
};
use rmpv::Value;
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

pub struct RequestProfile {
    started: Option<Instant>,
    pub stages: Vec<(&'static str, f64)>,
}

impl RequestProfile {
    pub fn new(enabled: bool) -> Self {
        Self {
            started: enabled.then(Instant::now),
            stages: Vec::new(),
        }
    }

    pub fn record(&mut self, stage: &'static str) {
        if let Some(started) = &mut self.started {
            let now = Instant::now();
            self.stages
                .push((stage, now.duration_since(*started).as_secs_f64()));
            *started = now;
        }
    }
}

pub struct Client {
    pid: u32,
    pub(crate) direct_rma: bool,
    pools: Vec<client::Client>,
    copies: Arc<crate::copy_executor::CopyExecutor>,
    send_buffers: Option<Arc<BufferPool>>,
    read_bytes: Option<std::num::NonZeroUsize>,
}

enum Plan {
    Reply(Packet),
    Routed(Box<Request>, Vec<(usize, Vec<usize>)>),
}

struct ShardRequest {
    endpoint: usize,
    positions: Vec<usize>,
    packet: Vec<Frame>,
    context: crate::trace::Context,
}

pub struct PreparedRequest(Prepared);

/// Admitted PUTs retain snapshots until their response is consumed. Returning
/// them earlier can overflow the idle cache while their producer still waits.
pub(crate) struct PendingBuffers {
    buffers: Vec<Arc<Vec<u8>>>,
    pool: Arc<BufferPool>,
}

impl Drop for PendingBuffers {
    fn drop(&mut self) {
        for owner in self.buffers.drain(..) {
            if let Ok(bytes) = Arc::try_unwrap(owner) {
                self.pool.recycle(bytes);
            }
        }
    }
}

/// Typed metadata and private grants; no registration or I/O has started.
pub(crate) struct PreparedRead(pub(crate) Vec<crate::transport::OutputRequest>);

impl PreparedRead {
    /// Bind the grouped transfer's native Read ceiling to its held admission
    /// credit. Final output is separate; this does not bound its allocation.
    pub(crate) fn with_read_bytes(mut self, bytes: std::num::NonZeroUsize) -> Self {
        for request in &mut self.0 {
            request.read_bytes = Some(bytes);
        }
        self
    }
}

/// Each ticket drains on drop, including a partial multi-endpoint submission.
pub(crate) struct PendingRead(Vec<client::PendingWrite>);

impl PendingRead {
    pub(crate) fn probe_ready(&mut self) -> bool {
        self.0.iter_mut().all(client::PendingWrite::probe_ready)
    }

    pub(crate) fn wait(self) -> std::result::Result<(), crate::output::ReadError> {
        let join = crate::trace::Span::new("routing.join", 0);
        let result = self.0.into_iter().try_for_each(client::PendingWrite::wait);
        join.finish(i32::from(result.is_err()));
        result
    }
}

/// Submission and completion are separate, but use the same connection owners.
/// Dropping an unfinished request drains every submitted RPC via PendingReply.
pub struct PendingRequest(Pending);

enum Pending {
    Single(client::PendingReply),
    Reply(Packet),
    Routed(Box<Request>, Vec<(Vec<usize>, client::PendingReply)>),
}

impl PendingRequest {
    /// Observe completion without waiting or returning caller credit.
    pub(crate) fn probe_ready(&mut self) -> bool {
        match &mut self.0 {
            Pending::Single(reply) => reply.probe_ready(),
            Pending::Reply(_) => true,
            Pending::Routed(_, calls) => calls.iter_mut().all(|(_, reply)| reply.probe_ready()),
        }
    }

    pub fn wait(self, profile: &mut RequestProfile) -> Result<Packet> {
        match self.0 {
            Pending::Single(reply) => {
                let result = reply.wait();
                profile.record("single_su_roundtrip");
                result
            }
            Pending::Reply(reply) => Ok(reply),
            Pending::Routed(request, calls) => {
                let replies = wait_replies(calls, profile)?;
                gather_replies(&request, replies, profile)
            }
        }
    }
}

/// Owns source snapshots until every column has completed or the batch drops.
/// Tokens are private protocol capabilities, never tracing attributes.
pub(crate) struct ReadLease {
    client: Arc<Client>,
    request: Request,
    tokens: BTreeMap<usize, String>,
    released: AtomicBool,
}

impl ReadLease {
    pub(crate) fn release(&self) -> Result<()> {
        // Fork checks precede both atomic changes and pool locks.
        self.client.check_process()?;
        if self.released.swap(true, Ordering::AcqRel) {
            return Ok(());
        }
        let release = crate::trace::Span::new("batch_read.release_sources", 0);
        let mut pending = vec![];
        let mut error = None;
        for (&endpoint, token) in &self.tokens {
            let mut request = self.request.clone();
            request.op = "get_rma_release".into();
            request.keys.clear();
            request.select_fields = None;
            request.read_lease = Some(token.clone());
            let submitted = rmp_serde::to_vec_named(&request)
                .map_err(|e| e.to_string())
                .and_then(|header| self.client.pools[endpoint].submit(vec![Frame::Owned(header)]));
            match submitted {
                Ok(reply) => pending.push((endpoint, reply)),
                Err(message) => {
                    self.client.pools[endpoint].close();
                    error.get_or_insert(message);
                }
            }
        }
        for (endpoint, reply) in pending {
            let result = reply.wait_frames().and_then(|packet| {
                protocol::validate_packet(&packet)?;
                if packet.len() != 1 {
                    return Err("snapshot release returned payload".into());
                }
                let response: Response =
                    rmp_serde::from_slice(&packet[0]).map_err(|e| e.to_string())?;
                match response.error {
                    Some(error) => Err(error),
                    None => Ok(()),
                }
            });
            if let Err(message) = result {
                self.client.pools[endpoint].close();
                error.get_or_insert(message);
            }
        }
        release.finish(i32::from(error.is_some()));
        error.map_or(Ok(()), Err)
    }
}

impl Drop for ReadLease {
    fn drop(&mut self) {
        let _ = self.release();
    }
}

enum Prepared {
    Single(Vec<Frame>),
    Reply(Packet),
    Routed(Box<Request>, Vec<ShardRequest>),
}

impl Client {
    pub fn new(
        backend: String,
        endpoints: Vec<String>,
        limit: usize,
        timeout: Duration,
        copy_concurrency: usize,
        queue_capacity: usize,
        cache_bytes: usize,
    ) -> Result<Self> {
        if !(1..=64).contains(&limit) {
            return Err("pool size must be 1..64".into());
        }
        if !(1..=64).contains(&copy_concurrency) {
            return Err("copy_concurrency must be in 1..64".into());
        }
        if endpoints.is_empty()
            || endpoints.len() > 64
            || endpoints.iter().collect::<BTreeSet<_>>().len() != endpoints.len()
        {
            return Err("expected 1..64 distinct storage endpoints".into());
        }
        let send_buffers = (backend == "ucx")
            .then(|| Arc::new(BufferPool::new("client.payload_buffer_pool", cache_bytes)));
        // A separate, client-wide bound for two persistent receive windows per
        // planned owner. Lazy connections cannot multiply the total budget.
        let direct_rma = backend == "ucx";
        let receive_window_bytes = if direct_rma {
            let bytes = std::env::var("TQ_UCX_READ_BYTES")
                .unwrap_or_else(|_| protocol::MAX_BYTES.to_string())
                .parse::<usize>()
                .map_err(|_| "TQ_UCX_READ_BYTES must be a positive client-wide byte budget")?;
            let per_owner = bytes / limit;
            if per_owner == 0 {
                return Err("RMA byte budget must cover every planned owner".into());
            }
            per_owner
        } else {
            cache_bytes / (endpoints.len() * limit * 2)
        };
        let backend = if direct_rma {
            "ucx-rma".to_string()
        } else {
            backend
        };
        let pools = if direct_rma {
            client::Client::new_peers(
                backend,
                endpoints,
                limit,
                timeout,
                queue_capacity,
                send_buffers.clone(),
                receive_window_bytes,
            )?
        } else {
            endpoints
                .into_iter()
                .map(|endpoint| {
                    client::Client::new(
                        backend.clone(),
                        endpoint,
                        limit,
                        timeout,
                        queue_capacity,
                        send_buffers.clone(),
                        receive_window_bytes,
                    )
                })
                .collect::<Result<_>>()?
        };
        Ok(Self {
            pid: std::process::id(),
            direct_rma,
            pools,
            copies: Arc::new(crate::copy_executor::CopyExecutor::new(copy_concurrency)?),
            send_buffers,
            read_bytes: direct_rma
                .then(|| std::num::NonZeroUsize::new(receive_window_bytes).unwrap()),
        })
    }

    pub fn check_process(&self) -> Result<()> {
        if self.pid != std::process::id() {
            return Err("client cannot be used after fork; create a new client".into());
        }
        Ok(())
    }

    pub(crate) fn read_parallelism(&self) -> usize {
        // A grouped read fans out once to each participating endpoint. Do not
        // multiply column jobs by the endpoint count or by lazy live workers.
        self.pools
            .iter()
            .map(client::Client::planned_owners)
            .min()
            .unwrap_or(1)
    }

    pub(crate) fn read_window_bytes(&self) -> Option<std::num::NonZeroUsize> {
        self.read_bytes
    }

    pub(crate) fn copy_executor(&self) -> &crate::copy_executor::CopyExecutor {
        &self.copies
    }

    pub fn prepare_connections(&self) -> Result<usize> {
        self.check_process()?;
        let mut prepared = 0;
        // Bound simultaneous initialization to one endpoint's owner budget.
        // Failure tears down earlier endpoints too; no partially ready client.
        for (index, pool) in self.pools.iter().enumerate() {
            match pool.prepare_connections() {
                Ok(count) => prepared += count,
                Err(error) => {
                    self.close();
                    return Err(format!("endpoint {index} preparation failed: {error}"));
                }
            }
        }
        Ok(prepared)
    }

    pub fn placements(&self, keys: &[String]) -> Vec<usize> {
        // Fixed FNV-1a keeps routing identical across clients, architectures and restarts.
        keys.iter()
            .map(|key| {
                let hash = key.bytes().fold(0xcbf29ce484222325u64, |hash, byte| {
                    (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3)
                });
                (hash % self.pools.len() as u64) as usize
            })
            .collect()
    }

    pub fn close(&self) {
        if self.pid != std::process::id() {
            return;
        }
        for pool in &self.pools {
            pool.close();
        }
        if let Some(buffers) = &self.send_buffers {
            buffers.close();
        }
    }

    pub(crate) fn receive_buffers(&self) -> Option<&Arc<BufferPool>> {
        // Share the configured cache with PUT snapshots; receive reuse must
        // not introduce a second retained-memory budget.
        self.send_buffers.as_ref()
    }

    /// Callers reserve the selected allocation capacity before copying payload.
    pub(crate) fn snapshot_capacity(&self, bytes: usize, budget: usize) -> Option<usize> {
        self.send_buffers
            .as_ref()
            .map(|pool| pool.reservation_capacity(bytes, budget))
    }

    pub fn call(&self, packet: &[&[u8]], profile: &mut RequestProfile) -> Result<Packet> {
        self.check_process()?;
        let _routing = crate::trace::Span::new("routing.call", 0);
        let prepare = crate::trace::Span::new("routing.prepare", 0);
        if self.pools.len() == 1 {
            let mut packet: Packet = self.pools[0].copy_packet(packet);
            let mut context = crate::trace::namespaced_context();
            context.0[4] = crate::trace::id();
            let _context = crate::trace::enter(context);
            if let Some(header) = packet.first_mut() {
                crate::trace::annotate(header, context);
            }
            prepare.finish(0);
            let response = self.pools[0].call(packet);
            profile.record("single_su_roundtrip");
            return response;
        }
        let (request, groups) = match self.plan(packet)? {
            Plan::Reply(reply) => return Ok(reply),
            Plan::Routed(request, groups) => (request, groups),
        };
        profile.record("routing_prepare");
        prepare.finish(0);
        let packets = split_groups(&request, &packet[1..], groups, &self.pools);
        self.dispatch(&request, packets, profile)
    }

    // Build independently owned per-SU packets while the caller still protects
    // mutable input memory. No array borrow is carried into the network phase.
    pub fn snapshot(
        &self,
        packet: &[&[u8]],
        profile: &mut RequestProfile,
    ) -> Result<PreparedRequest> {
        let (header, payload) = packet.split_first().ok_or("invalid frame count")?;
        let plans = payload
            .iter()
            .map(|bytes| CopyPlan::new(vec![*bytes]))
            .collect::<Result<Vec<_>>>()?;
        self.snapshot_sources(header, &plans, profile)
    }

    /// Snapshot a logical frame stream directly into the normal owned send
    /// layout. Sources stay protected through the synchronous copy and are
    /// never retained by transport. This is shared by contiguous and encoded
    /// inputs, including callbacks; only source representation differs.
    pub(crate) fn snapshot_sources(
        &self,
        header: &[u8],
        payload: &[CopyPlan<'_>],
        profile: &mut RequestProfile,
    ) -> Result<PreparedRequest> {
        self.check_process()?;
        let lengths: Vec<_> = payload.iter().map(CopyPlan::len).collect();
        protocol::validate_lengths(
            lengths.len() + 1,
            std::iter::once(header.len()).chain(lengths.iter().copied()),
        )?;
        let _snapshot =
            crate::trace::Span::new("routing.snapshot", lengths.iter().map(|n| *n as u64).sum());
        if self.pools.len() == 1 {
            let flattened;
            let plans = if self.send_buffers.is_some() {
                flattened = vec![CopyPlan::new(
                    payload
                        .iter()
                        .flat_map(|p| p.pieces().iter().copied())
                        .collect(),
                )?];
                &flattened
            } else {
                payload
            };
            let mut data: Packet = plans
                .iter()
                .map(|plan| {
                    self.send_buffers.as_ref().map_or_else(
                        || Vec::with_capacity(plan.len()),
                        |pool| pool.take_initialized(plan.len()),
                    )
                })
                .collect();
            self.copies
                .copy_owned(&mut data, plans, "routing.snapshot_worker")?;
            let mut frames = vec![Frame::Owned(header.to_vec())];
            if self.send_buffers.is_some() {
                frames.extend(Frame::split_payload(data.remove(0), &lengths)?);
            } else {
                frames.extend(data.into_iter().map(Frame::Owned));
            }
            profile.record("scatter_snapshot");
            return Ok(PreparedRequest(Prepared::Single(frames)));
        }
        let (request, groups) = match self.plan_lengths(header, &lengths)? {
            Plan::Reply(reply) => return Ok(PreparedRequest(Prepared::Reply(reply))),
            Plan::Routed(request, groups) => (request, groups),
        };
        profile.record("routing_prepare");
        let packets = self.copy_groups(&request, payload, groups, None)?;
        profile.record("scatter_snapshot");
        Ok(PreparedRequest(Prepared::Routed(request, packets)))
    }

    fn copy_groups(
        &self,
        request: &Request,
        payload: &[CopyPlan<'_>],
        groups: Vec<(usize, Vec<usize>)>,
        reserved_capacity: Option<usize>,
    ) -> Result<Vec<ShardRequest>> {
        let observing = crate::copy_observation::enabled();
        let preparing = observing.then(|| crate::trace::Span::new("copy.routing_prepare", 0));
        let mut shards = vec![];
        let mut plans = vec![];
        let mut spans = vec![];
        let mut lengths = vec![];
        for (endpoint, positions) in groups {
            let mut context = crate::trace::namespaced_context();
            context.0[4] = crate::trace::id();
            context.0[5] = endpoint as u64;
            let _context = crate::trace::enter(context);
            let mut span = crate::trace::Span::new("routing.split", 0);
            let (mut part, mut selected) = split_plan(request, payload, &positions)?;
            // GET groups fields in name order. Use that same physical order in
            // shared PUT slabs, so neighboring fields need one exact source
            // registration. Move plans, never payload bytes; callbacks retain
            // their original input order and ZMQ keeps its per-frame layout.
            if self.send_buffers.is_some() && part.op == "put" && part.callback.is_none() {
                let mut columns: Vec<_> = part.fields.drain(..).zip(selected).collect();
                columns.sort_unstable_by(|a, b| a.0.name.cmp(&b.0.name));
                (part.fields, selected) = columns.into_iter().unzip();
            }
            // The header is still typed here. Attach the same trace context
            // before encoding, without decoding all row metadata just to add it.
            if crate::trace::enabled() {
                part.trace = Some(context);
            }
            let header = rmp_serde::to_vec_named(&part).map_err(|e| e.to_string())?;
            span.set_bytes(selected.iter().map(|p| p.len() as u64).sum());
            lengths.push(selected.iter().map(CopyPlan::len).collect::<Vec<_>>());
            plans.extend(selected);
            shards.push(ShardRequest {
                endpoint,
                positions,
                packet: vec![Frame::Owned(header)],
                context,
            });
            spans.push(span);
        }
        // A single slab bounds allocation and registration independently of
        // shard count. Each packet sends only its initialized byte ranges.
        let mut data = if let Some(pool) = &self.send_buffers {
            let combined = CopyPlan::new(
                plans
                    .iter()
                    .flat_map(|plan| plan.pieces().iter().copied())
                    .collect(),
            )?;
            let bytes = match reserved_capacity {
                Some(capacity) if capacity < combined.len() => {
                    return Err("snapshot allocation exceeds reserved capacity".into());
                }
                Some(capacity) => pool.take_reserved(capacity),
                None => pool.take_initialized(combined.len()),
            };
            plans = vec![combined];
            vec![bytes]
        } else {
            plans
                .iter()
                .map(|plan| Vec::with_capacity(plan.len()))
                .collect()
        };
        // Avoid faulting unused capacity on first use or fixed-length reuse.
        // Observed growth justifies stabilizing the admitted range.
        let registration_capacity = reserved_capacity.filter(|_| {
            data.iter()
                .zip(&plans)
                .any(|(bytes, plan)| !bytes.is_empty() && bytes.len() < plan.len())
        });
        if let Some(preparing) = preparing {
            preparing.finish(0);
        }
        // Metadata and destinations are prepared once. Work is then divided by
        // bytes across all fields and peers, without extending any input borrow
        // into the network phase or changing RPC/callback grouping.
        let copied = self
            .copies
            .copy_owned(&mut data, &plans, "routing.snapshot_worker");
        let _finishing = observing.then(|| crate::trace::Span::new("copy.routing_finish", 0));
        for span in spans {
            span.finish(i32::from(copied.is_err()));
        }
        copied?;
        let mut frames = if self.send_buffers.is_some() {
            Frame::split_payload(
                data.remove(0),
                &lengths.iter().flatten().copied().collect::<Vec<_>>(),
            )?
        } else {
            data.into_iter().map(Frame::Owned).collect()
        };
        if let Some(capacity) = registration_capacity
            && let Some(last) = frames.iter_mut().rev().find(|frame| !frame.is_empty())
        {
            last.register_spare(capacity)?;
        }
        let mut frames = frames.into_iter();
        for (shard, lengths) in shards.iter_mut().zip(lengths) {
            shard.packet.extend(frames.by_ref().take(lengths.len()));
        }
        Ok(shards)
    }

    /// The native batch has already decoded its layout. Keep the same payload
    /// validation, owned copy and per-shard submission as the packet interface.
    #[cfg(test)]
    pub(crate) fn snapshot_put(
        &self,
        request: &Request,
        payload: &[&[u8]],
        reserved_capacity: Option<usize>,
        profile: &mut RequestProfile,
    ) -> Result<PreparedRequest> {
        let plans = payload
            .iter()
            .map(|bytes| CopyPlan::new(vec![*bytes]))
            .collect::<Result<Vec<_>>>()?;
        self.snapshot_put_sources(request, &plans, reserved_capacity, profile)
    }

    pub(crate) fn snapshot_put_sources(
        &self,
        request: &Request,
        payload: &[CopyPlan<'_>],
        reserved_capacity: Option<usize>,
        profile: &mut RequestProfile,
    ) -> Result<PreparedRequest> {
        self.check_process()?;
        let _snapshot = crate::trace::Span::new(
            "routing.snapshot",
            payload.iter().map(|b| b.len() as u64).sum(),
        );
        let validating =
            crate::copy_observation::enabled().then(|| crate::trace::Span::new("copy.validate", 0));
        if request.op != "put" {
            return Err("expected put request".into());
        }
        let lengths: Vec<_> = payload.iter().map(CopyPlan::len).collect();
        SimpleStorage::validate_lengths(request, lengths.iter().copied())?;
        let header = rmp_serde::to_vec_named(request).map_err(|e| e.to_string())?;
        protocol::validate_lengths(
            payload.len() + 1,
            std::iter::once(header.len()).chain(lengths),
        )?;
        let mut groups = vec![vec![]; self.pools.len()];
        for (row, endpoint) in self.placements(&request.keys).into_iter().enumerate() {
            groups[endpoint].push(row);
        }
        let groups = groups
            .into_iter()
            .enumerate()
            .filter(|(_, rows)| !rows.is_empty())
            .collect();
        if let Some(validating) = validating {
            validating.finish(0);
        }
        let packets = self.copy_groups(request, payload, groups, reserved_capacity)?;
        profile.record("scatter_snapshot");
        Ok(PreparedRequest(Prepared::Routed(
            Box::new(request.clone()),
            packets,
        )))
    }

    pub fn call_prepared(
        &self,
        prepared: PreparedRequest,
        profile: &mut RequestProfile,
    ) -> Result<Packet> {
        self.check_process()?;
        let _routing = crate::trace::Span::new("routing.call", 0);
        self.submit_prepared(prepared, profile)?.wait(profile)
    }

    /// Accept only independently owned snapshots. Submission may wait for the
    /// existing bounded queue; a Python caller must end input borrows first.
    pub fn submit_prepared(
        &self,
        prepared: PreparedRequest,
        profile: &mut RequestProfile,
    ) -> Result<PendingRequest> {
        self.check_process()?;
        match prepared.0 {
            Prepared::Single(mut packet) => {
                let mut context = crate::trace::namespaced_context();
                context.0[4] = crate::trace::id();
                let _context = crate::trace::enter(context);
                if let Some(Frame::Owned(header)) = packet.first_mut() {
                    crate::trace::annotate(header, context);
                }
                let pending = self.pools[0].submit(packet)?;
                profile.record("single_su_submit");
                Ok(PendingRequest(Pending::Single(pending)))
            }
            Prepared::Reply(reply) => Ok(PendingRequest(Pending::Reply(reply))),
            Prepared::Routed(request, packets) => {
                let calls = self.submit_shards(packets.into_iter().map(Ok), profile)?;
                Ok(PendingRequest(Pending::Routed(request, calls)))
            }
        }
    }

    pub(crate) fn retain_put_buffers(&self, prepared: &PreparedRequest) -> Option<PendingBuffers> {
        let pool = self.send_buffers.as_ref()?;
        let mut buffers = BTreeMap::new();
        let mut retain = |packet: &[Frame]| {
            for frame in packet {
                if let Frame::Shared { owner, .. } = frame {
                    buffers
                        .entry(Arc::as_ptr(owner))
                        .or_insert_with(|| Arc::clone(owner));
                }
            }
        };
        match &prepared.0 {
            Prepared::Single(packet) => retain(packet),
            Prepared::Routed(_, shards) => {
                for shard in shards {
                    retain(&shard.packet);
                }
            }
            Prepared::Reply(_) => (),
        }
        Some(PendingBuffers {
            buffers: buffers.into_values().collect(),
            pool: Arc::clone(pool),
        })
    }

    fn plan(&self, packet: &[&[u8]]) -> Result<Plan> {
        protocol::validate_packet(packet)?;
        self.plan_lengths(
            packet[0],
            &packet[1..].iter().map(|b| b.len()).collect::<Vec<_>>(),
        )
    }

    fn plan_lengths(&self, header: &[u8], lengths: &[usize]) -> Result<Plan> {
        let request: Box<Request> = match rmp_serde::from_slice(header) {
            Ok(request) => request,
            Err(error) => return Ok(Plan::Reply(protocol::error(error.to_string()))),
        };
        if request
            .parser_args
            .as_ref()
            .is_some_and(|args| args.len() != request.keys.len())
        {
            return Ok(Plan::Reply(protocol::error("parser_args must match keys")));
        }
        if matches!(request.op.as_str(), "put" | "update") {
            if let Err(error) = SimpleStorage::validate_lengths(&request, lengths.iter().copied()) {
                return Ok(Plan::Reply(protocol::error(error)));
            }
            if request
                .tags
                .as_ref()
                .is_some_and(|tags| tags.len() != request.keys.len())
            {
                return Err("tag count mismatch".into());
            }
        } else if !lengths.is_empty() {
            return Err("unexpected payload".into());
        }
        let mut groups = vec![vec![]; self.pools.len()];
        for (row, shard) in self.placements(&request.keys).into_iter().enumerate() {
            groups[shard].push(row);
        }
        let broadcast = matches!(request.op.as_str(), "list" | "ping" | "stats");
        let groups = groups
            .into_iter()
            .enumerate()
            .filter(|(_, positions)| broadcast || !positions.is_empty())
            .collect();
        Ok(Plan::Routed(request, groups))
    }

    fn dispatch(
        &self,
        request: &Request,
        packets: impl Iterator<Item = Result<ShardRequest>>,
        profile: &mut RequestProfile,
    ) -> Result<Packet> {
        let replies = self.dispatch_replies(packets, profile)?;
        gather_replies(request, replies, profile)
    }
    fn dispatch_replies(
        &self,
        packets: impl Iterator<Item = Result<ShardRequest>>,
        profile: &mut RequestProfile,
    ) -> Result<Vec<Reply>> {
        wait_replies(self.submit_shards(packets, profile)?, profile)
    }

    fn submit_shards(
        &self,
        packets: impl Iterator<Item = Result<ShardRequest>>,
        profile: &mut RequestProfile,
    ) -> Result<Vec<(Vec<usize>, client::PendingReply)>> {
        let mut calls = vec![];
        for outgoing in packets {
            let ShardRequest {
                endpoint,
                positions,
                packet,
                context,
            } = outgoing?;
            let _context = crate::trace::enter(context);
            calls.push((positions, self.pools[endpoint].submit(packet)?));
        }
        profile.record("scatter_submit");
        Ok(calls)
    }

    pub fn get_into(
        &self,
        header: &[u8],
        output: &Arc<crate::output::BatchOutput>,
        index: usize,
    ) -> std::result::Result<(), crate::output::ReadError> {
        self.check_process()?;
        let request: Request = rmp_serde::from_slice(header).map_err(|e| e.to_string())?;
        self.read_into(&request, output, index)
    }

    pub fn read_into(
        &self,
        request: &Request,
        output: &Arc<crate::output::BatchOutput>,
        index: usize,
    ) -> std::result::Result<(), crate::output::ReadError> {
        self.check_process()?;
        if request.op != "get" || request.callback.is_some() || !request.fields.is_empty() {
            return Err("output path requires an ordinary GET".to_string().into());
        }
        let grant = output.begin(index, &request.keys)?;
        self.read_grant(request, grant, None)
    }

    pub(crate) fn read_grant(
        &self,
        request: &Request,
        grant: crate::output::WriteGrant,
        lease: Option<&ReadLease>,
    ) -> std::result::Result<(), crate::output::ReadError> {
        self.submit_read(self.prepare_read(request, grant, lease)?)?
            .wait()
    }

    /// Own all request metadata and grants before an I/O owner starts mapping.
    pub(crate) fn prepare_read(
        &self,
        request: &Request,
        grant: crate::output::WriteGrant,
        lease: Option<&ReadLease>,
    ) -> std::result::Result<PreparedRead, crate::output::ReadError> {
        self.check_process()?;
        grant.reclaim_with(&self.copies);
        let mut request = request.clone();
        if let Some(lease) = lease {
            if lease.released.load(Ordering::Acquire) {
                return Err("read snapshot already released".to_string().into());
            }
            request.op = "get_rma_column".into();
        } else if self.direct_rma {
            request.op = "get_rma".into();
        }
        let request = &request;
        let mut groups = vec![];
        let mut snapshot_rows = vec![];
        for (endpoint, positions) in self.read_groups(request) {
            // Repeated requests retain the original snapshot. Their byte
            // size follows the existing two-window Read credit, not SU count.
            let windows = if let (Some(_), Some(bytes)) = (lease, self.read_bytes) {
                grant.row_windows(&positions, (bytes.get() / 2).max(1))?
            } else {
                vec![0..positions.len()]
            };
            let split_snapshot = lease.is_some() && windows.len() > 1;
            for rows in windows {
                snapshot_rows.push(split_snapshot.then(|| rows.clone()));
                groups.push((endpoint, positions[rows].to_vec()));
            }
        }
        let grants = grant.split(
            &groups
                .iter()
                .map(|(_, rows)| rows.clone())
                .collect::<Vec<_>>(),
        )?;
        let mut requests = vec![];
        for (((endpoint, positions), grant), rows) in
            groups.into_iter().zip(grants).zip(snapshot_rows)
        {
            let (mut part, _) = split_plan(request, &[], &positions)?;
            part.read_rows = rows;
            if let Some(lease) = lease {
                part.read_lease = Some(
                    lease
                        .tokens
                        .get(&endpoint)
                        .ok_or("missing endpoint snapshot".to_string())?
                        .clone(),
                );
            }
            let mut context = crate::trace::namespaced_context();
            context.0[4] = crate::trace::id();
            context.0[5] = endpoint as u64;
            let _context = crate::trace::enter(context);
            // As with PUT shards, keep tracing on the typed request. Decoding
            // the encoded key list into a value tree would perturb GET planning.
            if crate::trace::enabled() {
                part.trace = Some(context);
            }
            let header = rmp_serde::to_vec_named(&part).map_err(|e| e.to_string())?;
            requests.push(crate::transport::OutputRequest {
                endpoint,
                packet: vec![Frame::Owned(header)],
                grant,
                context,
                read_bytes: None,
            });
        }
        Ok(PreparedRead(requests))
    }

    pub(crate) fn submit_read(&self, prepared: PreparedRead) -> Result<PendingRead> {
        self.submit_read_notified(prepared, None)
    }

    /// Group source snapshots by physical endpoint, then partition the final
    /// row order using the existing Read credit. No payload is materialized.
    pub(crate) fn prepare_merged_read(
        &self,
        parts: &[(&ReadLease, &[usize])],
        fields: Vec<String>,
        grant: crate::output::WriteGrant,
    ) -> std::result::Result<PreparedRead, crate::output::ReadError> {
        self.check_process()?;
        grant.reclaim_with(&self.copies);
        let count = parts.iter().map(|(_, rows)| rows.len()).sum();
        let mut keys = vec![String::new(); count];
        let mut sources = vec![vec![]; self.pools.len()];
        for &(lease, order) in parts {
            let request = &lease.request;
            if request.keys.len() != order.len()
                || lease.released.load(Ordering::Acquire)
                || !std::ptr::eq(self, lease.client.as_ref())
            {
                return Err("invalid merged read source".to_string().into());
            }
            for (&position, key) in order.iter().zip(&request.keys) {
                let slot = keys
                    .get_mut(position)
                    .ok_or("invalid merged read position".to_string())?;
                if !slot.is_empty() {
                    return Err("duplicate merged read position".to_string().into());
                }
                *slot = key.clone();
            }
            for (endpoint, rows) in self.read_groups(request) {
                sources[endpoint].push(protocol::ReadSource {
                    partition: request.partition.clone(),
                    token: lease
                        .tokens
                        .get(&endpoint)
                        .ok_or("missing endpoint snapshot".to_string())?
                        .clone(),
                    rows: (0..rows.len()).collect(),
                    positions: rows.into_iter().map(|row| order[row]).collect(),
                });
            }
        }
        let mut groups = vec![];
        let mut headers = vec![];
        for (endpoint, sources) in sources.into_iter().enumerate() {
            let mut rows: Vec<_> = sources
                .iter()
                .enumerate()
                .flat_map(|(source, part)| {
                    part.positions
                        .iter()
                        .copied()
                        .enumerate()
                        .map(move |(row, position)| (position, source, row))
                })
                .collect();
            rows.sort_unstable_by_key(|&(position, _, _)| position);
            if rows.is_empty() {
                continue;
            }
            let positions: Vec<_> = rows.iter().map(|&(position, _, _)| position).collect();
            let windows = if let Some(bytes) = self.read_bytes {
                grant.row_windows(&positions, (bytes.get() / 2).max(1))?
            } else {
                vec![0..rows.len()]
            };
            for window in windows {
                let selected = &rows[window.clone()];
                let mut read_sources = vec![];
                for (source, part) in sources.iter().enumerate() {
                    let selected_rows: Vec<_> = selected
                        .iter()
                        .enumerate()
                        .filter(|(_, (_, index, _))| *index == source)
                        .collect();
                    if selected_rows.is_empty() {
                        continue;
                    }
                    read_sources.push(protocol::ReadSource {
                        partition: part.partition.clone(),
                        token: part.token.clone(),
                        rows: selected_rows.iter().map(|(_, (_, _, row))| *row).collect(),
                        positions: selected_rows
                            .iter()
                            .map(|(position, _)| *position)
                            .collect(),
                    });
                }
                let mut context = crate::trace::namespaced_context();
                context.0[4] = crate::trace::id();
                context.0[5] = endpoint as u64;
                let request = Request {
                    version: protocol::VERSION,
                    op: "get_rma_batch".into(),
                    keys: selected
                        .iter()
                        .map(|&(position, _, _)| keys[position].clone())
                        .collect(),
                    select_fields: Some(fields.clone()),
                    compact_fields: true,
                    read_sources,
                    trace: crate::trace::enabled().then_some(context),
                    ..Default::default()
                };
                groups.push(positions[window].to_vec());
                headers.push((
                    endpoint,
                    context,
                    rmp_serde::to_vec_named(&request).map_err(|e| e.to_string())?,
                ));
            }
        }
        let grants = grant.split(&groups)?;
        Ok(PreparedRead(
            headers
                .into_iter()
                .zip(grants)
                .map(
                    |((endpoint, context, header), grant)| crate::transport::OutputRequest {
                        endpoint,
                        packet: vec![Frame::Owned(header)],
                        grant,
                        context,
                        read_bytes: None,
                    },
                )
                .collect(),
        ))
    }

    pub(crate) fn submit_read_notified(
        &self,
        prepared: PreparedRead,
        completion: Option<Arc<client::CompletionSignal>>,
    ) -> Result<PendingRead> {
        self.check_process()?;
        let requests = prepared.0;
        if self.direct_rma {
            return self.pools[0]
                .submit_group(requests, Arc::clone(&self.copies), completion)
                .map(|reply| PendingRead(vec![reply]));
        }
        let mut pending = vec![];
        for request in requests {
            let _context = crate::trace::enter(request.context);
            pending.push(self.pools[request.endpoint].submit_into(
                request.packet,
                request.grant,
                Arc::clone(&self.copies),
                completion.clone(),
            )?);
        }
        // Tickets drain before returning on any failure, including a later
        // submission. No private output or chunk credit can escape live writes.
        Ok(PendingRead(pending))
    }

    fn read_groups(&self, request: &Request) -> Vec<(usize, Vec<usize>)> {
        let mut groups = vec![vec![]; self.pools.len()];
        for (row, shard) in self.placements(&request.keys).into_iter().enumerate() {
            groups[shard].push(row);
        }
        groups
            .into_iter()
            .enumerate()
            .filter(|(_, rows)| !rows.is_empty())
            .collect()
    }

    fn read_replies(&self, request: &Request) -> Result<Vec<Reply>> {
        self.check_process()?;
        self.dispatch_replies(
            split_groups(request, &[], self.read_groups(request), &self.pools),
            &mut RequestProfile::new(false),
        )
    }

    pub(crate) fn begin_read(
        self: &Arc<Self>,
        request: &Request,
    ) -> std::result::Result<(Response, ReadLease), crate::output::ReadError> {
        self.check_process()?;
        if !self.direct_rma {
            return Err("read snapshots require direct RMA".to_string().into());
        }
        let mut begin = request.clone();
        begin.op = "get_rma_begin".into();
        let packets = split_groups(&begin, &[], self.read_groups(&begin), &self.pools)
            .collect::<Result<Vec<_>>>()?;
        let mut lease = ReadLease {
            client: Arc::clone(self),
            request: request.clone(),
            tokens: BTreeMap::new(),
            released: AtomicBool::new(false),
        };
        let mut calls = vec![];
        let mut error = None;
        for shard in packets {
            let _context = crate::trace::enter(shard.context);
            match self.pools[shard.endpoint].submit(shard.packet) {
                Ok(reply) => calls.push((shard.endpoint, shard.positions, reply)),
                Err(message) => {
                    error = Some(message);
                    break;
                }
            }
        }
        let mut replies = vec![];
        // Drain AND decode every submitted begin, even after failure, so no
        // successfully created snapshot is orphaned by a later endpoint error.
        for (endpoint, positions, pending) in calls {
            let result = pending.wait_frames().and_then(|packet| {
                protocol::validate_packet(&packet)?;
                if packet.len() != 1 {
                    return Err("snapshot begin returned payload".into());
                }
                let mut response: Response =
                    rmp_serde::from_slice(&packet[0]).map_err(|e| e.to_string())?;
                if let Some(message) = &response.error {
                    error.get_or_insert(message.clone());
                    return Ok(None);
                }
                let token = response
                    .data
                    .as_str()
                    .filter(|s| s.len() == 32 && s.bytes().all(|b| b.is_ascii_hexdigit()))
                    .ok_or("invalid read snapshot token")?
                    .to_string();
                lease.tokens.insert(endpoint, token);
                response.expand(positions.len())?;
                response.data = Value::Nil;
                Ok(Some(response))
            });
            match result {
                Ok(Some(response)) => replies.push((positions, response, vec![])),
                Ok(None) => (),
                Err(message) => {
                    // A malformed reply may conceal a newly created token.
                    // Closing its session is the only safe recovery path.
                    self.pools[endpoint].close();
                    error.get_or_insert(message);
                }
            }
        }
        if let Some(error) = error {
            return Err(crate::output::ReadError::Response(error));
        }
        let (response, _) =
            merge_parts(request, replies).map_err(crate::output::ReadError::Response)?;
        Ok((response, lease))
    }

    pub fn read_owned(
        &self,
        request: &Request,
    ) -> std::result::Result<(Response, Packet), crate::output::ReadError> {
        let replies = self.read_replies(request)?;
        // Preserve the single-peer ownership handoff, without an extra gather.
        if replies.len() == 1 {
            let (positions, response, payload) = replies.into_iter().next().unwrap();
            if let Some(error) = &response.error {
                return Err(crate::output::ReadError::Response(error.clone()));
            }
            if positions.iter().copied().ne(0..request.keys.len()) || response.keys != request.keys
            {
                return Err("storage returned unexpected keys".to_string().into());
            }
            return Ok((
                response,
                payload.into_iter().map(Frame::into_owned).collect(),
            ));
        }
        merge_parts(request, replies).map_err(crate::output::ReadError::Response)
    }
}

fn split_groups<'a>(
    request: &'a Request,
    payload: &'a [&[u8]],
    groups: Vec<(usize, Vec<usize>)>,
    pools: &'a [client::Client],
) -> impl Iterator<Item = Result<ShardRequest>> + 'a {
    groups.into_iter().map(|(endpoint, positions)| {
        let mut context = crate::trace::namespaced_context();
        context.0[4] = crate::trace::id();
        context.0[5] = endpoint as u64;
        let _context = crate::trace::enter(context);
        let mut span = crate::trace::Span::new("routing.split", 0);
        let mut packet = split(request, payload, &positions, &pools[endpoint])?;
        crate::trace::annotate(&mut packet[0], context);
        span.set_bytes(packet.iter().skip(1).map(|b| b.len() as u64).sum());
        span.finish(0);
        Ok(ShardRequest {
            endpoint,
            positions,
            packet: packet.into_iter().map(Frame::Owned).collect(),
            context,
        })
    })
}

fn split(
    request: &Request,
    payload: &[&[u8]],
    positions: &[usize],
    pool: &client::Client,
) -> Result<Packet> {
    let payload = payload
        .iter()
        .map(|bytes| CopyPlan::new(vec![*bytes]))
        .collect::<Result<Vec<_>>>()?;
    let (part, plans) = split_plan(request, &payload, positions)?;
    let mut data = Vec::with_capacity(plans.len() + 1);
    data.push(rmp_serde::to_vec_named(&part).map_err(|e| e.to_string())?);
    for plan in plans {
        let mut bytes = pool.payload_buffer(plan.len());
        // The non-snapshot entry preserves its existing lazy, sequential submit
        // behavior. Both entries share the same row/schema planning.
        for piece in plan.pieces() {
            bytes.extend_from_slice(piece);
        }
        data.push(bytes);
    }
    Ok(data)
}

fn split_plan<'a>(
    request: &Request,
    payload: &[CopyPlan<'a>],
    positions: &[usize],
) -> Result<(Request, Vec<CopyPlan<'a>>)> {
    let mut part = request.clone();
    part.keys = positions
        .iter()
        .map(|&row| request.keys[row].clone())
        .collect();
    part.tags = request
        .tags
        .as_ref()
        .map(|tags| positions.iter().map(|&row| tags[row].clone()).collect());
    part.parser_args = request
        .parser_args
        .as_ref()
        .map(|args| positions.iter().map(|&row| args[row].clone()).collect());
    let mut data = vec![];
    for (field, blob) in part.fields.iter_mut().zip(payload) {
        let mut offsets = vec![0];
        for size in field.sizes.iter() {
            offsets.push(offsets.last().unwrap() + size);
        }
        data.push(blob.select(positions.iter().map(|&row| offsets[row]..offsets[row + 1]))?);
        field.shapes = field.shapes.select(positions);
        field.sizes = field.sizes.select(positions);
    }
    Ok((part, data))
}

pub(crate) type Reply<B = Frame> = (Vec<usize>, Response, Vec<B>);

fn wait_replies(
    calls: Vec<(Vec<usize>, client::PendingReply)>,
    profile: &mut RequestProfile,
) -> Result<Vec<Reply>> {
    let join = crate::trace::Span::new("routing.join", 0);
    // Any early error drains the remaining owned tickets before returning.
    let replies = calls
        .into_iter()
        .map(|(positions, pending)| {
            let mut packet = pending.wait_frames()?;
            let mut response: Response =
                rmp_serde::from_slice(&packet.remove(0)).map_err(|e| e.to_string())?;
            response.expand(positions.len())?;
            Ok((positions, response, packet))
        })
        .collect::<Result<Vec<_>>>()?;
    join.finish(0);
    profile.record("scatter_join");
    Ok(replies)
}

fn gather_replies(
    request: &Request,
    replies: Vec<Reply>,
    profile: &mut RequestProfile,
) -> Result<Packet> {
    let mut gather = crate::trace::Span::new("routing.gather", 0);
    let result = merge(request, replies);
    if let Ok(packet) = &result {
        gather.set_bytes(packet.iter().skip(1).map(|b| b.len() as u64).sum());
    }
    gather.finish(i32::from(result.is_err()));
    profile.record("gather");
    Ok(match result {
        Ok(packet) => packet,
        Err(error) => protocol::error(error),
    })
}

fn merge(request: &Request, replies: Vec<Reply>) -> Result<Packet> {
    let (response, payload) = merge_parts(request, replies)?;
    let packet = protocol::reply(response, payload);
    protocol::validate_packet(&packet)?;
    Ok(packet)
}

fn merge_parts(request: &Request, replies: Vec<Reply>) -> Result<(Response, Packet)> {
    for (positions, response, _) in &replies {
        if let Some(error) = &response.error {
            return Err(error.clone());
        }
        if matches!(request.op.as_str(), "put" | "update" | "get" | "layout")
            && response.keys
                != positions
                    .iter()
                    .map(|&row| request.keys[row].clone())
                    .collect::<Vec<_>>()
        {
            return Err("storage returned unexpected keys".into());
        }
    }
    let mut response = Response::default();
    let mut payload = vec![];
    match request.op.as_str() {
        "stats" => {
            let mut units = vec![];
            for (_, part, _) in replies {
                let Value::Array(mut stats) = part.data else {
                    return Err("invalid storage statistics".into());
                };
                if stats.len() != 1 || !stats[0].is_map() {
                    return Err("expected one statistics record per storage unit".into());
                }
                units.append(&mut stats);
            }
            response.data = Value::Array(units);
        }
        "ping" => {
            if replies
                .iter()
                .any(|(_, response, _)| response.data != Value::from(protocol::VERSION))
            {
                return Err("storage protocol version mismatch".into());
            }
            response.data = Value::from(protocol::VERSION);
        }
        "put" | "update" => {
            response.keys = request.keys.clone();
            response.tags = vec![Value::Nil; request.keys.len()];
            let mut fields = BTreeSet::new();
            for (positions, part, _) in replies {
                if part.tags.len() != positions.len() {
                    return Err("storage returned invalid tags".into());
                }
                for (row, tags) in positions.into_iter().zip(part.tags) {
                    response.tags[row] = tags;
                }
                for name in part.data.as_array().ok_or("invalid field names")? {
                    fields.insert(name.as_str().ok_or("invalid field name")?.to_string());
                }
            }
            response.data = protocol::strings(fields);
        }
        "get" | "layout" => {
            response.keys = request.keys.clone();
            if request.op == "layout"
                && replies
                    .iter()
                    .all(|(_, part, _)| !part.read_groups.is_empty())
            {
                for (source, (positions, part, _)) in replies.iter().enumerate() {
                    let order: Vec<_> = part
                        .read_groups
                        .iter()
                        .flat_map(|g| g.rows.iter().copied())
                        .collect();
                    crate::read_plan::validate_order(&order, positions.len())?;
                    for group in &part.read_groups {
                        response.read_groups.push(crate::read_plan::ReadGroup {
                            source,
                            rows: group.rows.iter().map(|&row| positions[row]).collect(),
                        });
                    }
                }
            }
            let mut names: Option<BTreeSet<String>> = None;
            for (_, part, _) in &replies {
                let current: BTreeSet<_> = part.fields.iter().map(|f| f.name.clone()).collect();
                names = Some(match names {
                    None => current,
                    Some(previous) => previous.intersection(&current).cloned().collect(),
                });
            }
            for name in names
                .filter(|names| !names.is_empty())
                .ok_or("no common ready fields")?
            {
                let mut field = Field {
                    name: name.clone(),
                    kind: String::new(),
                    dtype: String::new(),
                    shapes: Default::default(),
                    sizes: Default::default(),
                };
                let mut rows = vec![None; request.keys.len()];
                let mut pieces = vec![&[][..]; request.keys.len()];
                for (positions, part, blobs) in &replies {
                    let index = part.fields.iter().position(|f| f.name == name).unwrap();
                    let source = &part.fields[index];
                    if !field.kind.is_empty()
                        && (field.kind != source.kind || field.dtype != source.dtype)
                    {
                        return Err(format!(
                            "incompatible field schema across storage units: {name}"
                        ));
                    }
                    field.kind = source.kind.clone();
                    field.dtype = source.dtype.clone();
                    if source.sizes.len() != positions.len()
                        || source.shapes.len() != positions.len()
                    {
                        return Err("storage returned invalid layout".into());
                    }
                    let mut offset = 0usize;
                    for (local, &row) in positions.iter().enumerate() {
                        let slot = rows.get_mut(row).ok_or("storage returned invalid row")?;
                        if slot.replace((source, local)).is_some() {
                            return Err("storage returned duplicate row".into());
                        }
                        let end = offset
                            .checked_add(source.sizes[local])
                            .ok_or("layout size overflow")?;
                        if request.op == "get" {
                            pieces[row] = blobs
                                .get(index)
                                .and_then(|b| b.get(offset..end))
                                .ok_or("invalid storage payload")?;
                        }
                        offset = end;
                    }
                    if request.op == "get" && blobs[index].len() != offset {
                        return Err("storage payload length mismatch".into());
                    }
                }
                let rows = rows
                    .into_iter()
                    .collect::<Option<Vec<_>>>()
                    .ok_or("storage omitted layout rows")?;
                field.shapes = crate::row_values::RowValues::from_refs(
                    rows.iter().map(|(source, row)| &source.shapes[*row]),
                );
                field.sizes = rows
                    .iter()
                    .map(|(source, row)| source.sizes[*row])
                    .collect();
                response.fields.push(field);
                if request.op == "get" {
                    let size = pieces
                        .iter()
                        .try_fold(0usize, |n, bytes| n.checked_add(bytes.len()))
                        .ok_or("response size overflow")?;
                    if size > protocol::MAX_BYTES
                        || payload.iter().map(Vec::len).sum::<usize>() > protocol::MAX_BYTES - size
                    {
                        return Err("get exceeds response byte limit".into());
                    }
                    let mut bytes = Vec::with_capacity(size);
                    for piece in pieces {
                        bytes.extend_from_slice(piece);
                    }
                    payload.push(bytes);
                }
            }
        }
        "list" => {
            let mut partitions: BTreeMap<String, BTreeMap<String, Value>> = BTreeMap::new();
            for (_, part, _) in replies {
                for (name, keys) in part.data.as_map().ok_or("invalid partition listing")? {
                    let entries = partitions
                        .entry(name.as_str().ok_or("invalid partition name")?.into())
                        .or_default();
                    merge_map(entries, keys)?;
                }
            }
            response.data = protocol::map(
                partitions
                    .into_iter()
                    .map(|(name, keys)| (name, protocol::map(keys))),
            );
        }
        "exists" | "describe" => {
            let mut entries = BTreeMap::new();
            for (_, part, _) in replies {
                merge_map(&mut entries, &part.data)?;
            }
            response.data = protocol::map(entries);
        }
        "clear" => (),
        _ => return Err(format!("unsupported operation: {}", request.op)),
    }
    Ok((response, payload))
}

fn merge_map(entries: &mut BTreeMap<String, Value>, value: &Value) -> Result<()> {
    for (key, value) in value.as_map().ok_or("invalid storage map")? {
        if entries
            .insert(key.as_str().ok_or("invalid key")?.into(), value.clone())
            .is_some()
        {
            return Err("key appears on more than one storage unit".into());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn composed_reads_preserve_partitions_versions_ragged_rows_and_bounded_windows() {
        for units in [1, 3, 8, 16] {
            for peers in [1, 2] {
                let mut client = Client::new(
                    "ucx".into(),
                    (0..peers)
                        .map(|n| format!("ucx://127.0.0.1:{}", n + 1))
                        .collect(),
                    2,
                    Duration::from_secs(1),
                    2,
                    2,
                    0,
                )
                .unwrap();
                client.read_bytes = std::num::NonZeroUsize::new(8);
                let client = Arc::new(client);
                let services: Vec<_> = (0..peers)
                    .map(|_| crate::server::Service::default())
                    .collect();
                let mut sessions: Vec<_> = services
                    .iter()
                    .map(|service| {
                        crate::read_snapshot::Session::new(Arc::clone(&service.read_snapshots))
                    })
                    .collect();
                let mut leases = vec![];
                let mut positions = vec![];
                let mut keys = vec![String::new(); units * 3];
                let mut sizes = vec![0; units * 3];
                let mut expected = vec![vec![]; units * 3];
                for unit in 0..units {
                    let request = Request {
                        version: protocol::VERSION,
                        op: "get".into(),
                        partition: format!("part-{unit}"),
                        keys: vec!["x".into(), "y".into(), "x".into()],
                        select_fields: Some(vec!["value".into()]),
                        ..Default::default()
                    };
                    let order: Vec<_> = (0..3).map(|row| (2 - row) * units + unit).collect();
                    for (row, &position) in order.iter().enumerate() {
                        keys[position] = request.keys[row].clone();
                        sizes[position] = if row == 1 { 0 } else { 2 };
                        expected[position] = vec![unit as u8 + 1; sizes[position]];
                    }
                    let mut tokens = BTreeMap::new();
                    for (endpoint, rows) in client.read_groups(&request) {
                        let mut begin = request.clone();
                        begin.keys = rows.iter().map(|&row| request.keys[row].clone()).collect();
                        let lengths: Vec<_> = rows.iter().map(|&row| sizes[order[row]]).collect();
                        let payload_bytes = lengths.iter().sum();
                        let owner = Arc::new(vec![unit as u8 + 1; payload_bytes]);
                        let column = crate::simple_storage::ColumnReadLease {
                            field: Field {
                                name: "value".into(),
                                kind: "tensor".into(),
                                dtype: "uint8".into(),
                                shapes: lengths.iter().map(|&n| vec![n]).collect(),
                                sizes: lengths.into(),
                            },
                            ranges: (0..payload_bytes)
                                .map(|n| Frame::shared(Arc::clone(&owner), n..n + 1))
                                .collect(),
                            payload_bytes,
                        };
                        let packet = sessions[endpoint]
                            .begin(Box::new(begin), vec![column])
                            .unwrap();
                        let response: Response = rmp_serde::from_slice(&packet[0]).unwrap();
                        tokens.insert(endpoint, response.data.as_str().unwrap().to_owned());
                    }
                    leases.push(ReadLease {
                        client: Arc::clone(&client),
                        request,
                        tokens,
                        released: AtomicBool::new(false),
                    });
                    positions.push(order);
                }
                let field = Field {
                    name: "value".into(),
                    kind: "tensor".into(),
                    dtype: "uint8".into(),
                    shapes: sizes.iter().map(|&n| vec![n]).collect(),
                    sizes: sizes.into(),
                };
                let output = Arc::new(
                    crate::output::BatchOutput::new(
                        keys.clone(),
                        vec![field],
                        vec![(0, keys.len())],
                    )
                    .unwrap(),
                );
                let grant = output.begin(0, &keys).unwrap();
                let parts: Vec<_> = leases
                    .iter()
                    .zip(&positions)
                    .map(|(l, p)| (l, p.as_slice()))
                    .collect();
                let prepared = client
                    .prepare_merged_read(&parts, vec!["value".into()], grant)
                    .unwrap();
                let count = prepared.0.len();
                for (index, request) in prepared.0.into_iter().enumerate() {
                    let crate::server::PreparedReply::Read {
                        request: header,
                        columns,
                    } = services[request.endpoint]
                        .prepare_transport_frames(request.packet, true)
                        .unwrap()
                    else {
                        panic!("expected composed views")
                    };
                    assert!(columns.iter().map(|c| c.payload_bytes).sum::<usize>() <= 4);
                    let mut response = Response {
                        keys: header.keys,
                        ..Default::default()
                    };
                    let mut payload = vec![];
                    for column in columns {
                        let (field, data) = column.into_frame(None);
                        response.fields.push(field);
                        payload.push(data);
                    }
                    response.compact();
                    request
                        .grant
                        .write_packet(protocol::reply(response, payload), client.copy_executor())
                        .unwrap();
                    if index + 1 < count {
                        assert!(output.finish().is_err());
                    }
                }
                let columns = output.finish().unwrap();
                assert_eq!(
                    columns[0].as_ref(),
                    expected.into_iter().flatten().collect::<Vec<_>>()
                );
                for lease in &leases {
                    lease.released.store(true, Ordering::Release);
                }
                drop(sessions);
                assert!(
                    services
                        .iter()
                        .all(|s| s.read_snapshots.count().unwrap() == 0)
                );
                client.close();
            }
        }
    }

    #[test]
    fn retained_snapshots_recycle_after_completion_without_reclaiming_live_aliases() {
        let client = Client::new(
            "ucx".into(),
            vec!["ucx://127.0.0.1:1".into()],
            1,
            Duration::from_secs(1),
            1,
            1,
            128,
        )
        .unwrap();
        let pool = client.send_buffers.as_ref().unwrap();
        for shared_elsewhere in [false, true] {
            let bytes = vec![17; 64];
            let address = bytes.as_ptr();
            let prepared = PreparedRequest(Prepared::Single(
                Frame::split_payload(bytes, &[31, 0, 33]).unwrap(),
            ));
            let retained = client.retain_put_buffers(&prepared).unwrap();
            assert_eq!(retained.buffers.len(), 1);
            let alias = shared_elsewhere.then(|| Arc::clone(&retained.buffers[0]));
            let Prepared::Single(packet) = prepared.0 else {
                unreachable!();
            };
            for frame in packet {
                frame.recycle(pool);
            }
            let held = pool.take(64);
            assert_ne!(held.as_ptr(), address);
            drop(retained);
            let recycled = pool.take(64);
            if let Some(alias) = alias {
                assert_ne!(recycled.as_ptr(), address);
                assert_eq!(*alias, vec![17; 64]);
            } else {
                assert_eq!(recycled.as_ptr(), address);
                assert!(recycled.is_empty());
            }
        }
        client.close();
    }

    #[test]
    fn endpoint_clients_reuse_one_client_owned_cache_without_opening_connections() {
        let client = Client::new(
            "ucx".into(),
            vec!["ucx://127.0.0.1:1".into(), "ucx://127.0.0.1:2".into()],
            1,
            Duration::from_secs(1),
            1,
            1,
            4096,
        )
        .unwrap();
        let cache = client.send_buffers.as_ref().unwrap();
        let bytes = Vec::with_capacity(4096);
        let address = bytes.as_ptr();
        cache.recycle(bytes);
        let held = client.pools[0].payload_buffer(4096);
        assert_eq!(held.as_ptr(), address);
        let simultaneous = client.pools[1].payload_buffer(4096);
        assert_ne!(held.as_ptr(), simultaneous.as_ptr());
        cache.recycle(held);
        let reused = client.pools[1].payload_buffer(4096);
        assert_eq!(reused.as_ptr(), address);
        assert!(reused.is_empty());
        client.close();
    }

    fn request() -> Request {
        Request {
            version: protocol::VERSION,
            op: "put".into(),
            partition: "snapshot".into(),
            keys: (0..16).map(|row| format!("key-{row}")).collect(),
            fields: vec![Field {
                name: "x".into(),
                kind: "tensor".into(),
                dtype: "uint8".into(),
                shapes: vec![vec![4]; 16].into(),
                sizes: vec![4; 16].into(),
            }],
            select_fields: None,
            tags: None,
            callback: None,
            parser_args: None,
            finalize: true,
            compact_fields: false,
            read_lease: None,
            trace: None,
            ..Default::default()
        }
    }

    #[test]
    fn prepared_submission_owns_bytes_and_wait_or_drop_drains_peers() {
        use std::{sync::mpsc, thread};
        // Successful wait, explicit drop, and partial-submission failure.
        for mode in 0..3 {
            let timeout = Duration::from_secs(3);
            let (ready, addresses) = mpsc::channel();
            let (seen, received) = mpsc::channel();
            let mut releases = Vec::new();
            let mut peers = Vec::new();
            for peer_index in 0..2 {
                let ready = ready.clone();
                let seen = seen.clone();
                let (release, gate) = mpsc::channel();
                releases.push(release);
                peers.push(thread::spawn(move || {
                    let context = zmq::Context::new();
                    let socket = context.socket(zmq::REP).unwrap();
                    socket.set_linger(0).unwrap();
                    socket.set_rcvtimeo(3000).unwrap();
                    socket.set_sndtimeo(3000).unwrap();
                    socket.bind("tcp://127.0.0.1:*").unwrap();
                    ready
                        .send((peer_index, socket.get_last_endpoint().unwrap().unwrap()))
                        .unwrap();
                    if mode == 2 && peer_index == 1 {
                        return;
                    }
                    let packet = socket.recv_multipart(0).unwrap();
                    let request: Request = rmp_serde::from_slice(&packet[0]).unwrap();
                    let expected: Vec<u8> = request
                        .keys
                        .iter()
                        .flat_map(|key| {
                            let row: u8 = key.strip_prefix("key-").unwrap().parse().unwrap();
                            (row * 4)..(row * 4 + 4)
                        })
                        .collect();
                    assert_eq!(packet[1], expected);
                    seen.send(()).unwrap();
                    gate.recv_timeout(timeout).unwrap();
                    socket
                        .send_multipart(
                            protocol::reply::<Vec<u8>>(
                                Response {
                                    tags: vec![Value::Nil; request.keys.len()],
                                    keys: request.keys,
                                    data: Value::Array(vec![Value::from("x")]),
                                    ..Default::default()
                                },
                                vec![],
                            ),
                            0,
                        )
                        .unwrap();
                }));
            }
            let mut endpoints: Vec<_> = (0..2)
                .map(|_| addresses.recv_timeout(timeout).unwrap())
                .collect();
            endpoints.sort_by_key(|(index, _)| *index);
            let endpoints = endpoints
                .into_iter()
                .map(|(_, endpoint)| endpoint)
                .collect();
            let client =
                Arc::new(Client::new("zmq".into(), endpoints, 1, timeout, 2, 2, 0).unwrap());
            if mode == 2 {
                client.pools[1].close();
            }
            let (submitted, submission) = mpsc::channel();
            let (finish, action) = mpsc::channel();
            let (done, completed) = mpsc::channel();
            let caller = {
                let client = Arc::clone(&client);
                thread::spawn(move || {
                    let request = request();
                    let header = rmp_serde::to_vec_named(&request).unwrap();
                    let mut bytes: Vec<u8> = (0..64).collect();
                    let mut profile = RequestProfile::new(false);
                    let prepared = client.snapshot(&[&header, &bytes], &mut profile).unwrap();
                    bytes.fill(255);
                    let pending = client.submit_prepared(prepared, &mut profile);
                    if mode == 2 {
                        assert!(pending.err().unwrap().contains("closed"));
                        done.send(()).unwrap();
                        return;
                    }
                    let pending = pending.unwrap();
                    submitted.send(()).unwrap();
                    action.recv_timeout(timeout).unwrap();
                    if mode == 1 {
                        drop(pending);
                    } else {
                        let packet = pending.wait(&mut profile).unwrap();
                        let response: Response = rmp_serde::from_slice(&packet[0]).unwrap();
                        assert!(response.error.is_none());
                        assert_eq!(response.keys, request.keys);
                    }
                    done.send(()).unwrap();
                })
            };
            // Submission returns while BOTH peer responses are withheld.
            if mode < 2 {
                submission.recv_timeout(timeout).unwrap();
            }
            let active_peers = if mode == 2 { 1 } else { 2 };
            for _ in 0..active_peers {
                received.recv_timeout(timeout).unwrap();
            }
            if mode < 2 {
                finish.send(()).unwrap();
            }
            assert!(completed.recv_timeout(Duration::from_millis(30)).is_err());
            for release in releases.into_iter().take(active_peers) {
                release.send(()).unwrap();
            }
            completed.recv_timeout(timeout).unwrap();
            caller.join().unwrap();
            client.close();
            for peer in peers {
                peer.join().unwrap();
            }
        }
    }

    #[test]
    fn later_submission_failure_drains_earlier_targeted_writes() {
        use std::{sync::mpsc, thread};
        let timeout = Duration::from_secs(3);
        let (ready, address) = mpsc::channel();
        let (started, seen) = mpsc::channel();
        let (release, gate) = mpsc::channel();
        let peer = thread::spawn(move || {
            let context = zmq::Context::new();
            let socket = context.socket(zmq::REP).unwrap();
            socket.set_linger(0).unwrap();
            socket.set_rcvtimeo(3000).unwrap();
            socket.set_sndtimeo(3000).unwrap();
            socket.bind("tcp://127.0.0.1:*").unwrap();
            ready
                .send(socket.get_last_endpoint().unwrap().unwrap())
                .unwrap();
            let packet = socket.recv_multipart(0).unwrap();
            let request: Request = rmp_serde::from_slice(&packet[0]).unwrap();
            started.send(()).unwrap();
            gate.recv_timeout(timeout).unwrap();
            let count = request.keys.len();
            let response: Packet = protocol::reply(
                Response {
                    keys: request.keys,
                    fields: vec![Field {
                        name: "x".into(),
                        kind: "tensor".into(),
                        dtype: "uint8".into(),
                        shapes: vec![vec![4]; count].into(),
                        sizes: vec![4; count].into(),
                    }],
                    ..Default::default()
                },
                vec![vec![42; 4 * count]],
            );
            socket.send_multipart(response, 0).unwrap();
        });
        let client = Client::new(
            "zmq".into(),
            vec![
                address.recv_timeout(timeout).unwrap(),
                "tcp://127.0.0.1:1".into(),
            ],
            1,
            timeout,
            2,
            2,
            0,
        )
        .unwrap();
        client.pools[1].close();
        let mut request = request();
        let out = Arc::new(
            crate::output::BatchOutput::new(
                request.keys.clone(),
                std::mem::take(&mut request.fields),
                vec![(0, request.keys.len())],
            )
            .unwrap(),
        );
        request.op = "get".into();
        assert_eq!(client.read_groups(&request).len(), 2);
        let (finished, returned) = mpsc::channel();
        let target = Arc::clone(&out);
        let running = thread::spawn(move || {
            finished
                .send(client.read_into(&request, &target, 0))
                .unwrap();
        });
        seen.recv_timeout(timeout).unwrap();
        assert!(returned.recv_timeout(Duration::from_millis(20)).is_err());
        release.send(()).unwrap();
        let error = returned.recv_timeout(timeout).unwrap().unwrap_err();
        assert!(
            matches!(error, crate::output::ReadError::Invalid(message) if message.contains("closed"))
        );
        running.join().unwrap();
        peer.join().unwrap();
        assert!(out.finish().is_err());
    }

    #[test]
    fn layout_merge_keeps_dense_rows_compact_and_rejects_missing_rows() {
        let mut request = request();
        request.op = "layout".into();
        let part = |positions: Vec<usize>| {
            let mut field = request.fields[0].clone();
            field.shapes = field.shapes.select(&positions);
            field.sizes = field.sizes.select(&positions);
            let response = Response {
                keys: positions
                    .iter()
                    .map(|&row| request.keys[row].clone())
                    .collect(),
                fields: vec![field],
                ..Default::default()
            };
            (positions, response, vec![])
        };
        let even: Vec<_> = (0..16).step_by(2).collect();
        let odd: Vec<_> = (1..16).step_by(2).collect();
        let (response, payload) =
            merge_parts(&request, vec![part(odd), part(even.clone())]).unwrap();
        assert!(payload.is_empty());
        assert_eq!(response.fields, request.fields);
        assert!(response.fields[0].shapes.repeated().is_some());
        assert!(response.fields[0].sizes.repeated().is_some());
        assert!(merge_parts(&request, vec![part(even)]).is_err());
    }

    fn client(units: usize) -> Client {
        client_backend(units, "zmq")
    }

    fn client_backend(units: usize, backend: &str) -> Client {
        Client::new(
            backend.into(),
            (0..units)
                .map(|i| format!("tcp://127.0.0.1:{}", 6000 + i))
                .collect(),
            1,
            Duration::from_secs(1),
            1,
            1,
            0,
        )
        .unwrap()
    }

    #[test]
    fn snapshot_read_windows_keep_endpoint_order_and_complete_output_authority() {
        for units in [1, 2, 3, 8, 16] {
            let mut client = client_backend(units, "ucx");
            client.read_bytes = std::num::NonZeroUsize::new(16);
            let client = Arc::new(client);
            let mut request = request();
            let output = Arc::new(
                crate::output::BatchOutput::new(
                    request.keys.clone(),
                    request.fields.clone(),
                    vec![(0, request.keys.len())],
                )
                .unwrap(),
            );
            request.op = "get".into();
            request.fields.clear();
            request.select_fields = Some(vec!["x".into()]);
            let original = client.read_groups(&request);
            let lease = ReadLease {
                client: Arc::clone(&client),
                request: request.clone(),
                tokens: original
                    .iter()
                    .map(|(endpoint, _)| (*endpoint, format!("lease-{endpoint}")))
                    .collect(),
                released: AtomicBool::new(false),
            };
            let prepared = client
                .prepare_read(
                    &request,
                    output.begin(0, &request.keys).unwrap(),
                    Some(&lease),
                )
                .unwrap();
            let mut seen = vec![vec![]; units];
            for part in prepared.0 {
                let header: Request = rmp_serde::from_slice(&part.packet[0]).unwrap();
                assert_eq!(header.op, "get_rma_column");
                assert!(header.keys.len() <= 2);
                let rows = &original
                    .iter()
                    .find(|(endpoint, _)| *endpoint == part.endpoint)
                    .unwrap()
                    .1;
                let range = header.read_rows.unwrap_or(0..rows.len());
                assert_eq!(
                    header.keys,
                    rows[range]
                        .iter()
                        .map(|&row| request.keys[row].clone())
                        .collect::<Vec<_>>()
                );
                assert_eq!(header.read_lease, Some(format!("lease-{}", part.endpoint)));
                seen[part.endpoint].extend(header.keys);
            }
            for (endpoint, rows) in original {
                assert_eq!(
                    seen[endpoint],
                    rows.iter()
                        .map(|&row| request.keys[row].clone())
                        .collect::<Vec<_>>()
                );
            }
            assert!(output.finish().is_err());
            lease.released.store(true, Ordering::Release);
        }
    }

    #[test]
    fn ucx_snapshots_share_one_slab_and_preserve_ragged_shard_ranges() {
        let mut request = request();
        request.fields.push(Field {
            name: "ragged".into(),
            kind: "tensor".into(),
            dtype: "uint8".into(),
            shapes: (0..16).map(|n| vec![n]).collect(),
            sizes: (0..16).collect(),
        });
        request.fields.push(Field {
            name: "empty".into(),
            kind: "tensor".into(),
            dtype: "uint8".into(),
            shapes: vec![vec![0]; 16].into(),
            sizes: vec![0; 16].into(),
        });
        let header = rmp_serde::to_vec_named(&request).unwrap();
        for units in [1, 2, 3, 16] {
            let mut client = client_backend(units, "ucx");
            client.copies = Arc::new(crate::copy_executor::CopyExecutor::new(8).unwrap());
            let mut dense: Vec<u8> = (0..64).collect();
            let mut ragged: Vec<u8> = (0..120).collect();
            let prepared = client
                .snapshot(
                    &[&header, &dense, &ragged, &[]],
                    &mut RequestProfile::new(false),
                )
                .unwrap();
            dense.fill(255);
            ragged.fill(255);
            let shards: Vec<_> = match prepared.0 {
                Prepared::Single(packet) => vec![((0..16).collect::<Vec<_>>(), packet)],
                Prepared::Routed(_, packets) => packets
                    .into_iter()
                    .map(|s| (s.positions, s.packet))
                    .collect(),
                _ => panic!("expected snapshot"),
            };
            let mut offset = 0;
            let mut shared_owner = None;
            for (positions, packet) in shards {
                let a: Vec<u8> = positions
                    .iter()
                    .flat_map(|&n| (n * 4..n * 4 + 4).map(|v| v as u8))
                    .collect();
                let b: Vec<u8> = positions
                    .iter()
                    .flat_map(|&n| (n * n.saturating_sub(1) / 2..n * (n + 1) / 2).map(|v| v as u8))
                    .collect();
                let header: Request = rmp_serde::from_slice(packet[0].as_ref()).unwrap();
                let fields: BTreeMap<_, _> = header
                    .fields
                    .iter()
                    .zip(&packet[1..])
                    .map(|(field, frame)| (field.name.as_str(), frame))
                    .collect();
                assert_eq!(fields["x"].as_ref(), a);
                assert_eq!(fields["ragged"].as_ref(), b);
                assert!(matches!(fields["empty"], Frame::Owned(bytes) if bytes.is_empty()));
                let Frame::Shared {
                    owner,
                    range,
                    registration_end,
                } = fields["x"]
                else {
                    panic!("snapshot must be shared ranges")
                };
                assert!(registration_end.is_none());
                let dense_start = offset + if units == 1 { 0 } else { b.len() };
                assert_eq!(range, &(dense_start..dense_start + a.len()));
                assert_eq!(owner.len(), 184);
                if let Some(previous) = shared_owner.replace(Arc::as_ptr(owner)) {
                    assert_eq!(previous, Arc::as_ptr(owner));
                }
                if !b.is_empty() {
                    let Frame::Shared {
                        owner: second,
                        range,
                        ..
                    } = fields["ragged"]
                    else {
                        panic!("ragged column lost its range")
                    };
                    assert!(Arc::ptr_eq(owner, second));
                    let ragged_start = offset + if units == 1 { a.len() } else { 0 };
                    assert_eq!(range, &(ragged_start..ragged_start + b.len()));
                }
                offset += a.len() + b.len();
            }
            assert_eq!(offset, 184);
        }
    }

    #[test]
    fn native_put_layout_pairs_fields_with_bytes_and_preserves_callback_order() {
        let mut request = request();
        let template = request.fields[0].clone();
        request.fields = ["b", "hidden", "a"]
            .into_iter()
            .map(|name| Field {
                name: name.into(),
                ..template.clone()
            })
            .collect();
        request.tags = Some((0..16).map(Value::from).collect());
        for backend in ["zmq", "ucx"] {
            for callback in [false, true] {
                request.callback = callback.then(|| Value::Binary(vec![7]));
                for units in [1, 3, 8, 16] {
                    let client = client_backend(units, backend);
                    let mut source: Vec<Vec<u8>> = (1..=3).map(|n| vec![n; 64]).collect();
                    let prepared = client
                        .snapshot_put(
                            &request,
                            &source.iter().map(Vec::as_slice).collect::<Vec<_>>(),
                            (backend == "ucx").then_some(256),
                            &mut RequestProfile::new(false),
                        )
                        .unwrap();
                    source.iter_mut().for_each(|bytes| bytes.fill(0));
                    let Prepared::Routed(original, shards) = prepared.0 else {
                        panic!("expected shards")
                    };
                    assert_eq!(original.fields, request.fields);
                    let mut shared_owner = None;
                    let mut registered_end = 0;
                    let mut padded_frames = 0;
                    for shard in shards {
                        let part: Request =
                            rmp_serde::from_slice(shard.packet[0].as_ref()).unwrap();
                        assert_eq!(part.callback, request.callback);
                        assert_eq!(
                            part.tags,
                            Some(shard.positions.iter().map(|&p| Value::from(p)).collect())
                        );
                        let names: Vec<_> = part.fields.iter().map(|f| f.name.as_str()).collect();
                        let canonical = backend == "ucx" && !callback;
                        assert_eq!(
                            names,
                            if canonical {
                                vec!["a", "b", "hidden"]
                            } else {
                                vec!["b", "hidden", "a"]
                            }
                        );
                        for (field, bytes) in part.fields.iter().zip(&shard.packet[1..]) {
                            let original = request
                                .fields
                                .iter()
                                .position(|f| f.name == field.name)
                                .unwrap();
                            assert_eq!(
                                bytes.as_ref(),
                                vec![original as u8 + 1; shard.positions.len() * 4]
                            );
                            if let Frame::Shared {
                                range,
                                registration_end,
                                ..
                            } = bytes
                            {
                                assert_eq!(range.start, registered_end);
                                registered_end = registration_end.unwrap_or(range.end);
                                padded_frames += usize::from(registration_end.is_some());
                            }
                        }
                        if canonical {
                            let frame = |index: usize| match &shard.packet[index] {
                                Frame::Shared { owner, range, .. } => (owner, range),
                                _ => panic!("expected shared payload"),
                            };
                            let (owner, a) = frame(1);
                            let (other, b) = frame(2);
                            let (_, hidden) = frame(3);
                            assert!(Arc::ptr_eq(owner, other));
                            assert_eq!(a.end, b.start);
                            // A combined a/b export ends before unrelated data.
                            assert_eq!(b.end, hidden.start);
                            assert_eq!(owner.len(), 192);
                            assert_eq!(owner.capacity(), 256);
                            if let Some(previous) = shared_owner.replace(Arc::as_ptr(owner)) {
                                assert_eq!(previous, Arc::as_ptr(owner));
                            }
                        }
                    }
                    assert_eq!(registered_end, if backend == "ucx" { 192 } else { 0 });
                    assert_eq!(padded_frames, 0);
                }
            }
        }
    }

    #[test]
    fn reused_snapshot_expands_registration_only_after_its_payload_grows() {
        for units in [1, 3, 8, 16] {
            let client = Client::new(
                "ucx".into(),
                (0..units)
                    .map(|n| format!("ucx://127.0.0.1:{}", n + 1))
                    .collect(),
                1,
                Duration::from_secs(1),
                1,
                1,
                128,
            )
            .unwrap();
            let mut request = request();
            let mut previous_length = 0;
            let mut address = None;
            for width in [3, 3, 2, 4, 4, 2, 5, 1, 1] {
                request.fields[0].shapes = vec![vec![width]; 16].into();
                request.fields[0].sizes = vec![width; 16].into();
                let source: Vec<_> = (0..16 * width).map(|n| n as u8).collect();
                let prepared = client
                    .snapshot_put(
                        &request,
                        &[&source],
                        Some(128),
                        &mut RequestProfile::new(false),
                    )
                    .unwrap();
                let retained = client.retain_put_buffers(&prepared).unwrap();
                assert_eq!(retained.buffers.len(), 1);
                let pointer = retained.buffers[0].as_ptr();
                if let Some(previous) = address.replace(pointer) {
                    assert_eq!(previous, pointer);
                }
                let Prepared::Routed(_, shards) = &prepared.0 else {
                    panic!("expected routed snapshot");
                };
                let growing = previous_length != 0 && previous_length < source.len();
                let (mut covered, mut padded) = (0, 0);
                for shard in shards {
                    let frame = &shard.packet[1];
                    let expected: Vec<_> = shard
                        .positions
                        .iter()
                        .flat_map(|&row| &source[row * width..(row + 1) * width])
                        .copied()
                        .collect();
                    assert_eq!(frame.as_ref(), expected);
                    let Frame::Shared {
                        range,
                        registration_end,
                        ..
                    } = frame
                    else {
                        panic!("expected shared payload");
                    };
                    assert_eq!(range.start, covered);
                    covered = registration_end.unwrap_or(range.end);
                    padded += usize::from(registration_end.is_some());
                }
                assert_eq!(covered, if growing { 128 } else { source.len() });
                assert_eq!(padded, usize::from(growing));
                previous_length = source.len();
                drop(prepared);
                drop(retained);
            }
        }
    }

    #[test]
    fn snapshot_owns_routed_payload_and_preserves_row_placement() {
        let client = client(4);
        let request = request();
        let header = rmp_serde::to_vec_named(&request).unwrap();
        let mut data: Vec<u8> = (0..64).collect();
        let expected = data.clone();
        let prepared = client
            .snapshot(&[&header, &data], &mut RequestProfile::new(false))
            .unwrap();
        data.fill(255);
        let Prepared::Routed(_, packets) = prepared.0 else {
            panic!("expected routed packets")
        };
        assert_eq!(packets.len(), 4);
        let mut rows = vec![];
        for packet in packets {
            let part: Request = rmp_serde::from_slice(&packet.packet[0]).unwrap();
            assert!(
                client
                    .placements(&part.keys)
                    .iter()
                    .all(|&unit| unit == packet.endpoint)
            );
            let bytes: Vec<_> = packet
                .positions
                .iter()
                .flat_map(|row| expected[row * 4..row * 4 + 4].iter().copied())
                .collect();
            assert_eq!(packet.packet[1].as_ref(), bytes);
            rows.extend(packet.positions);
        }
        rows.sort_unstable();
        assert_eq!(rows, (0..16).collect::<Vec<_>>());
    }

    #[test]
    fn segmented_sources_match_contiguous_snapshots_for_each_transport_layout() {
        let mut request = request();
        let bytes: Vec<u8> = (0..64).collect();
        // Pieces deliberately split inside rows; duplicate/empty piece offsets
        // must not corrupt selection or allocate a full intermediate frame.
        let source = CopyPlan::new(vec![
            &[],
            &bytes[..3],
            &bytes[3..27],
            &[],
            &bytes[27..],
            &[],
        ])
        .unwrap();
        for backend in ["zmq", "ucx"] {
            for units in [1, 2, 4] {
                for callback in [None, Some(Value::Binary(vec![1, 2, 3]))] {
                    request.callback = callback;
                    let header = rmp_serde::to_vec_named(&request).unwrap();
                    let client = client_backend(units, backend);
                    let expected = client
                        .snapshot(&[&header, &bytes], &mut RequestProfile::new(false))
                        .unwrap();
                    let actual = client
                        .snapshot_sources(
                            &header,
                            std::slice::from_ref(&source),
                            &mut RequestProfile::new(false),
                        )
                        .unwrap();
                    let packets = |prepared: PreparedRequest| match prepared.0 {
                        Prepared::Single(packet) => {
                            vec![packet.into_iter().map(|f| f.to_vec()).collect::<Packet>()]
                        }
                        Prepared::Routed(_, shards) => shards
                            .into_iter()
                            .map(|shard| {
                                shard
                                    .packet
                                    .into_iter()
                                    .map(|f| f.to_vec())
                                    .collect::<Packet>()
                            })
                            .collect(),
                        Prepared::Reply(_) => panic!("expected a valid snapshot"),
                    };
                    assert_eq!(packets(actual), packets(expected));
                }
            }
        }
    }

    #[test]
    fn single_snapshot_owns_input_and_invalid_routed_layout_is_rejected() {
        let mut request = request();
        let header = rmp_serde::to_vec_named(&request).unwrap();
        let mut data = vec![71; 64];
        let prepared = client(1)
            .snapshot(&[&header, &data], &mut RequestProfile::new(false))
            .unwrap();
        data.fill(0);
        let Prepared::Single(packet) = prepared.0 else {
            panic!("expected direct packet")
        };
        assert_eq!(packet[1].as_ref(), vec![71; 64]);
        request.fields[0].sizes[0] = 3;
        let header = rmp_serde::to_vec_named(&request).unwrap();
        let prepared = client(4)
            .snapshot(&[&header, &data], &mut RequestProfile::new(false))
            .unwrap();
        assert!(matches!(prepared.0, Prepared::Reply(_)));
    }

    #[test]
    fn parallel_snapshots_preserve_dense_ragged_rows_and_endpoint_order() {
        let mut request = request();
        request.fields.push(Field {
            name: "ragged".into(),
            kind: "tensor".into(),
            dtype: "uint8".into(),
            shapes: (0..16).map(|n| vec![n]).collect(),
            sizes: (0..16).collect(),
        });
        let header = rmp_serde::to_vec_named(&request).unwrap();
        let dense: Vec<u8> = (0..64).collect();
        let ragged: Vec<u8> = (0..120).collect();
        for units in [2, 3, 4, 16] {
            let mut client = client(units);
            let prepared = client
                .snapshot(&[&header, &dense, &ragged], &mut RequestProfile::new(false))
                .unwrap();
            let Prepared::Routed(_, expected) = prepared.0 else {
                panic!("expected routed packets");
            };
            for workers in [2, 3, 8, 64] {
                client.copies = Arc::new(crate::copy_executor::CopyExecutor::new(workers).unwrap());
                let prepared = client
                    .snapshot(&[&header, &dense, &ragged], &mut RequestProfile::new(false))
                    .unwrap();
                let Prepared::Routed(_, actual) = prepared.0 else {
                    panic!("expected routed packets");
                };
                assert_eq!(actual.len(), expected.len());
                for (actual, expected) in actual.iter().zip(&expected) {
                    assert_eq!(actual.endpoint, expected.endpoint);
                    assert_eq!(actual.positions, expected.positions);
                    assert_eq!(
                        actual.packet.iter().map(AsRef::as_ref).collect::<Vec<_>>(),
                        expected
                            .packet
                            .iter()
                            .map(AsRef::as_ref)
                            .collect::<Vec<_>>()
                    );
                }
            }
        }
    }
}

#[cfg(all(test, feature = "ucx"))]
mod put_snapshot_probe {
    include!("../scripts/diagnostics/put_snapshot_probe.rs");
}

#[cfg(all(test, feature = "ucx"))]
mod put_copy_layout_probe {
    include!("../scripts/diagnostics/put_copy_layout_probe.rs");
}

#[cfg(test)]
mod put_ready_probe {
    include!("../scripts/diagnostics/put_ready_probe.rs");
}
