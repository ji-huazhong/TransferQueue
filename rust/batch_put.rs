// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

//! One PUT plan and bounded execution; Python payload is borrowed only to copy.
use crate::{
    Result,
    batch_budget::{Budget, Permit},
    protocol::{self, ColumnLayout, Field, Request, Response},
    routing::{Client, PendingBuffers, PendingRequest, PreparedRequest, RequestProfile},
    row_values::RowValues,
    storage_index::StorageIndex,
    trace,
};
use rmpv::Value;
use std::{
    collections::{BTreeSet, VecDeque},
    ops::Range,
    sync::Arc,
};

#[derive(serde::Deserialize)]
pub struct PutSpec {
    pub keys: Vec<String>,
    pub partition: String,
    pub columns: Vec<ColumnLayout>,
    pub tags: Option<Vec<Value>>,
    pub callback: Option<Value>,
}

/// Keep caller chunk/argument errors distinct from rejected wire layouts.
#[derive(Debug)]
pub enum PlanError {
    Argument(String),
    Layout(String),
}

impl From<String> for PlanError {
    fn from(error: String) -> Self {
        Self::Argument(error)
    }
}

impl From<&str> for PlanError {
    fn from(error: &str) -> Self {
        Self::Argument(error.into())
    }
}

enum Offsets {
    Dense(usize),
    Variable(Vec<usize>),
}

impl Offsets {
    fn at(&self, row: usize) -> usize {
        match self {
            Self::Dense(size) => row * size,
            Self::Variable(offsets) => offsets[row],
        }
    }
}

pub struct PutPlan {
    request: Request,
    offsets: Vec<Offsets>,
    pub lengths: Vec<usize>,
    ranges: Vec<Range<usize>>,
    weights: Vec<usize>,
}

fn slice_rows<T: Clone + PartialEq>(values: &RowValues<T>, rows: &Range<usize>) -> RowValues<T> {
    match values {
        RowValues::Repeated { value, .. } => RowValues::Repeated {
            value: value.clone(),
            count: rows.len(),
        },
        RowValues::PerRow(values) => values[rows.clone()].to_vec().into(),
    }
}

impl PutPlan {
    pub fn matches_source_rows(
        &self,
        column: usize,
        sizes: impl IntoIterator<Item = usize>,
    ) -> bool {
        self.request
            .fields
            .get(column)
            .is_some_and(|field| field.sizes.iter().copied().eq(sizes))
    }
    pub fn new(
        keys: Vec<String>,
        partition: String,
        columns: Vec<ColumnLayout>,
        tags: Option<Vec<Value>>,
        callback: Option<Vec<u8>>,
        limit: usize,
    ) -> std::result::Result<Self, PlanError> {
        let _plan = trace::Span::new("batch_put.plan", 0);
        if keys.is_empty() || keys.iter().any(String::is_empty) {
            return Err("keys must be nonempty strings".into());
        }
        if limit == 0 || limit > protocol::MAX_BYTES / 2 {
            return Err("invalid put batch chunk limit".into());
        }
        if columns.len() >= protocol::MAX_FRAMES {
            return Err(PlanError::Layout("invalid put batch field count".into()));
        }
        let count = keys.len();
        let fields = columns
            .into_iter()
            .map(|column| column.into_field(count))
            .collect::<Result<Vec<_>>>()
            .map_err(PlanError::Layout)?;
        let request = Request {
            version: protocol::VERSION,
            op: "put".into(),
            partition,
            keys,
            fields,
            select_fields: None,
            tags,
            callback: callback.map(Value::Binary),
            parser_args: None,
            finalize: true,
            compact_fields: false,
            read_lease: None,
            trace: None,
            ..Default::default()
        };
        StorageIndex::default().validate_put(&request)?;
        let mut offsets = vec![];
        let mut lengths = vec![];
        let mut sizes = vec![0usize; count];
        for field in &request.fields {
            lengths.push(field.validate_rows(count).map_err(PlanError::Layout)?);
            if let Some(&size) = field.sizes.repeated() {
                offsets.push(Offsets::Dense(size));
            } else {
                let mut prefix = Vec::with_capacity(count + 1);
                prefix.push(0usize);
                for size in field.sizes.iter() {
                    prefix.push(
                        prefix
                            .last()
                            .unwrap()
                            .checked_add(*size)
                            .ok_or("put column size overflow")?,
                    );
                }
                offsets.push(Offsets::Variable(prefix));
            }
            for (total, size) in sizes.iter_mut().zip(field.sizes.iter()) {
                *total = total.checked_add(*size).ok_or("put row size overflow")?;
            }
        }
        let mut ranges = vec![];
        let mut weights = vec![];
        let (mut start, mut weight) = (0, 0);
        for (row, size) in sizes.into_iter().enumerate() {
            if size > limit {
                return Err(
                    "one row exceeds chunk_bytes; increase the configured chunk size".into(),
                );
            }
            if size > limit - weight {
                ranges.push(start..row);
                weights.push(weight);
                start = row;
                weight = 0;
            }
            weight += size;
        }
        ranges.push(start..count);
        weights.push(weight);
        if request.callback.is_some() && ranges.len() != 1 {
            return Err(
                "parser requests must fit one transfer block to preserve per-SU callback semantics"
                    .into(),
            );
        }
        Ok(Self {
            request,
            offsets,
            lengths,
            ranges,
            weights,
        })
    }

    fn request(&self, index: usize, context: trace::Context) -> Request {
        let rows = &self.ranges[index];
        Request {
            version: protocol::VERSION,
            op: "put".into(),
            partition: self.request.partition.clone(),
            keys: self.request.keys[rows.clone()].to_vec(),
            fields: self
                .request
                .fields
                .iter()
                .map(|field| Field {
                    name: field.name.clone(),
                    kind: field.kind.clone(),
                    dtype: field.dtype.clone(),
                    shapes: slice_rows(&field.shapes, rows),
                    sizes: slice_rows(&field.sizes, rows),
                })
                .collect(),
            tags: self
                .request
                .tags
                .as_ref()
                .map(|tags| tags[rows.clone()].to_vec()),
            callback: self.request.callback.clone(),
            select_fields: None,
            parser_args: None,
            finalize: true,
            compact_fields: false,
            read_lease: None,
            trace: Some(context),
            ..Default::default()
        }
    }
}

/// Owns admitted destination capacity without borrowing input. Field order
/// releases any unused destination before returning its budget credit.
pub struct Work {
    pub request: Request,
    pub ranges: Vec<Range<usize>>,
    pub rows: Range<usize>,
    pub context: trace::Context,
    pub(crate) snapshot: Option<Vec<u8>>,
    index: usize,
    permit: Permit,
}

struct PendingChunk {
    // Drain, recycle snapshots, then return credit so the admitted producer
    // can reuse those addresses without competing with a completion burst.
    request: PendingRequest,
    _buffers: Option<PendingBuffers>,
    _permit: Permit,
    index: usize,
    context: trace::Context,
}

pub struct PutRun {
    // Drain before the run releases its last client/budget references.
    pending: VecDeque<PendingChunk>,
    client: Arc<Client>,
    plan: PutPlan,
    budget: Arc<Budget>,
    next: usize,
    consumed: usize,
    tags: Vec<Value>,
    names: BTreeSet<String>,
    context: trace::Context,
    pub profile: RequestProfile,
}

impl PutRun {
    pub fn new(
        client: Arc<Client>,
        plan: PutPlan,
        budget: Arc<Budget>,
        profile: RequestProfile,
    ) -> Self {
        Self {
            client,
            plan,
            budget,
            pending: VecDeque::new(),
            next: 0,
            consumed: 0,
            tags: vec![],
            names: BTreeSet::new(),
            context: trace::context(),
            profile,
        }
    }

    /// May wait for credit or consume an older response. Run outside the GIL.
    pub fn advance(&mut self) -> Result<Option<Work>> {
        self.client.check_process()?;
        loop {
            if self.next == self.plan.ranges.len() {
                while !self.pending.is_empty() {
                    self.consume()?;
                }
                return Ok(None);
            }
            // Recycle a completed snapshot before preparing another chunk, even
            // when credit remains. An unfinished request never blocks this check.
            if self
                .pending
                .front_mut()
                .is_some_and(|pending| pending.request.probe_ready())
            {
                self.consume()?;
            }
            let bytes = self.plan.weights[self.next];
            // Charge the allocation, including spare capacity, before copying.
            // Capacity classes keep nearby variable-length chunks on the same
            // cached addresses without changing their rows or wire lengths.
            let snapshot_capacity = self.client.snapshot_capacity(bytes, self.budget.capacity);
            let permit = self
                .budget
                .reserve(snapshot_capacity.unwrap_or(bytes), self.pending.is_empty())?;
            let Some(permit) = permit else {
                self.consume()?;
                continue;
            };
            let index = self.next;
            let mut context = self.context;
            context.0[3] = index as u64;
            let request = self.plan.request(index, context);
            let rows = &self.plan.ranges[index];
            let ranges: Vec<_> = self
                .plan
                .offsets
                .iter()
                .map(|offsets| offsets.at(rows.start)..offsets.at(rows.end))
                .collect();
            let header = rmp_serde::to_vec_named(&request).map_err(|e| e.to_string())?;
            protocol::validate_lengths(
                ranges.len() + 1,
                std::iter::once(header.len()).chain(ranges.iter().map(Range::len)),
            )?;
            // Claim the charged buffer before returning to Python. Waiting for
            // the GIL must not strand reusable bytes in a full idle cache.
            let snapshot = {
                let _context = trace::enter(context);
                self.client
                    .receive_buffers()
                    .zip(snapshot_capacity)
                    .map(|(pool, capacity)| pool.take_reserved(capacity))
            };
            self.next += 1;
            return Ok(Some(Work {
                request,
                ranges,
                rows: rows.clone(),
                context,
                snapshot,
                index,
                permit,
            }));
        }
    }

    #[cfg(test)]
    pub fn snapshot(&mut self, work: &mut Work, payload: &[&[u8]]) -> Result<PreparedRequest> {
        self.client.snapshot_put(
            &work.request,
            payload,
            work.snapshot.take(),
            &mut self.profile,
        )
    }

    pub fn snapshot_sources(
        &mut self,
        work: &mut Work,
        payload: &[crate::copy_executor::CopyPlan<'_>],
    ) -> Result<PreparedRequest> {
        self.client.snapshot_put_sources(
            &work.request,
            payload,
            work.snapshot.take(),
            &mut self.profile,
        )
    }

    /// Submission or error draining may wait for I/O. Run outside the GIL.
    pub fn submit(&mut self, work: Work, prepared: PreparedRequest) -> Result<()> {
        let _context = trace::enter(work.context);
        let buffers = self.client.retain_put_buffers(&prepared);
        let request = self.client.submit_prepared(prepared, &mut self.profile)?;
        self.pending.push_back(PendingChunk {
            request,
            _buffers: buffers,
            _permit: work.permit,
            index: work.index,
            context: work.context,
        });
        Ok(())
    }

    fn consume(&mut self) -> Result<()> {
        let pending = self
            .pending
            .pop_front()
            .ok_or("put batch made no progress")?;
        let _context = trace::enter(pending.context);
        let _wait = trace::Span::new("ffi.request_wait", 0);
        let packet = pending.request.wait(&mut self.profile)?;
        protocol::validate_packet(&packet)?;
        if packet.len() != 1 {
            return Err("put response returned unexpected payload".into());
        }
        let response: Response = rmp_serde::from_slice(&packet[0]).map_err(|e| e.to_string())?;
        if let Some(error) = response.error {
            return Err(error);
        }
        let rows = &self.plan.ranges[pending.index];
        if pending.index != self.consumed
            || response.keys != self.plan.request.keys[rows.clone()]
            || response.tags.len() != rows.len()
        {
            return Err("storage returned invalid put batch keys or tags".into());
        }
        for name in response.data.as_array().ok_or("invalid field names")? {
            self.names
                .insert(name.as_str().ok_or("invalid field name")?.to_string());
        }
        self.tags.extend(response.tags);
        self.consumed += 1;
        // Response data is consumed before the permit is dropped.
        drop(packet);
        Ok(())
    }

    pub fn finish(&mut self) -> Result<(Vec<Value>, Vec<String>)> {
        if self.consumed != self.plan.ranges.len() || !self.pending.is_empty() {
            return Err("put batch is incomplete".into());
        }
        Ok((
            std::mem::take(&mut self.tags),
            std::mem::take(&mut self.names).into_iter().collect(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::RowLayout;
    use std::{sync::mpsc, thread, time::Duration};

    fn dense(size: usize) -> ColumnLayout {
        ColumnLayout {
            name: "x".into(),
            kind: "tensor".into(),
            dtype: "uint8".into(),
            layout: RowLayout::Dense {
                shape: vec![size],
                size,
            },
        }
    }

    #[test]
    fn capacity_classes_reserve_spare_bytes_without_enlarging_the_budget() {
        for (capacity, cache_bytes, cached, expected) in [
            (20, 128, 0, 20),
            (31, 128, 0, 20),
            (40, 128, 0, 32),
            (40, 24, 0, 20),
            (40, 0, 0, 20),
            (80, 128, 64, 64),
            (40, 128, 64, 32),
        ] {
            let client = Arc::new(
                Client::new(
                    "ucx".into(),
                    vec!["tcp://127.0.0.1:6000".into()],
                    1,
                    Duration::from_secs(1),
                    1,
                    1,
                    cache_bytes,
                )
                .unwrap(),
            );
            client.receive_buffers().unwrap().recycle(vec![9; cached]);
            let budget = Budget::new(capacity, 2, 1.0).unwrap();
            let plan = PutPlan::new(
                vec!["a".into(), "b".into()],
                "p".into(),
                vec![dense(10)],
                None,
                None,
                20,
            )
            .unwrap();
            let mut run = PutRun::new(
                client.clone(),
                plan,
                budget.clone(),
                RequestProfile::new(false),
            );
            let mut work = run.advance().unwrap().unwrap();
            assert_eq!(work.snapshot.as_ref().map(Vec::capacity), Some(expected));
            assert_eq!(budget.usage().unwrap(), (expected, 1));
            assert!(
                budget
                    .reserve(capacity - expected + 1, false)
                    .unwrap()
                    .is_none()
            );
            let prepared = run.snapshot(&mut work, &[&[7; 20]]).unwrap();
            drop(prepared);
            drop(work);
            assert_eq!(budget.usage().unwrap(), (0, 0));
            client.close();
        }
    }

    #[test]
    fn admitted_work_claims_reusable_buffers_before_other_producers_return() {
        let client = Arc::new(
            Client::new(
                "ucx".into(),
                vec!["tcp://127.0.0.1:6000".into()],
                1,
                Duration::from_secs(1),
                1,
                1,
                64,
            )
            .unwrap(),
        );
        let pool = client.receive_buffers().unwrap();
        let first = vec![7; 64];
        let second = vec![9; 64];
        let addresses = [first.as_ptr(), second.as_ptr()];
        let budget = Budget::new(128, 2, 1.0).unwrap();
        let mut runs: Vec<_> = (0..2)
            .map(|index| {
                PutRun::new(
                    client.clone(),
                    PutPlan::new(
                        vec![format!("k{index}")],
                        "p".into(),
                        vec![dense(64)],
                        None,
                        None,
                        64,
                    )
                    .unwrap(),
                    budget.clone(),
                    RequestProfile::new(false),
                )
            })
            .collect();
        pool.recycle(first);
        let first = runs[0].advance().unwrap().unwrap();
        // Simulate another completion while the first producer waits for Python.
        // The idle cache can retain one buffer; the budget admits both requests.
        pool.recycle(second);
        let second = runs[1].advance().unwrap().unwrap();
        for (work, address) in [&first, &second].into_iter().zip(addresses) {
            assert_eq!(work.snapshot.as_ref().unwrap().as_ptr(), address);
        }
        assert_eq!(budget.usage().unwrap(), (128, 2));
        drop(first);
        assert_eq!(budget.usage().unwrap(), (64, 1));
        drop(second);
        assert_eq!(budget.usage().unwrap(), (0, 0));
        client.close();
    }

    #[test]
    fn next_chunk_consumes_a_completed_response_while_credit_remains() {
        for backend in ["zmq"]
            .into_iter()
            .chain(cfg!(feature = "ucx").then_some("ucx"))
        {
            let endpoint = if backend == "ucx" {
                "ucx://127.0.0.1:0"
            } else {
                "tcp://127.0.0.1:0"
            };
            let mut server = crate::transport::Server::start(backend, endpoint, 2, 0).unwrap();
            let bytes = 64 * 1024;
            let client = Arc::new(
                Client::new(
                    backend.into(),
                    vec![server.endpoint.clone()],
                    2,
                    Duration::from_secs(5),
                    2,
                    2,
                    bytes,
                )
                .unwrap(),
            );
            let pool = client.receive_buffers();
            let address = pool.as_ref().map(|pool| {
                let buffer = pool.take(bytes);
                let address = buffer.as_ptr();
                pool.recycle(buffer);
                address
            });
            let budget = Budget::new(2 * bytes, 2, 5.0).unwrap();
            let plan = PutPlan::new(
                vec!["first".into(), "second".into()],
                "p".into(),
                vec![dense(bytes)],
                None,
                None,
                bytes,
            )
            .unwrap();
            let mut run = PutRun::new(
                client.clone(),
                plan,
                budget.clone(),
                RequestProfile::new(false),
            );
            let mut first = run.advance().unwrap().unwrap();
            let prepared = run.snapshot(&mut first, &[&vec![7; bytes]]).unwrap();
            run.submit(first, prepared).unwrap();
            let deadline = std::time::Instant::now() + Duration::from_secs(5);
            while !run.pending[0].request.probe_ready() {
                assert!(std::time::Instant::now() < deadline);
                thread::yield_now();
            }
            assert_eq!(budget.usage().unwrap(), (bytes, 1));
            let mut second = run.advance().unwrap().unwrap();
            assert_eq!(run.consumed, 1);
            assert!(run.pending.is_empty());
            assert_eq!(budget.usage().unwrap(), (bytes, 1));
            assert_eq!(
                second.snapshot.as_ref().map(|buffer| buffer.as_ptr()),
                address
            );
            let prepared = run.snapshot(&mut second, &[&vec![9; bytes]]).unwrap();
            run.submit(second, prepared).unwrap();
            assert!(run.advance().unwrap().is_none());
            let (tags, names) = run.finish().unwrap();
            assert_eq!(tags.len(), 2);
            assert_eq!(names, ["x"]);
            assert_eq!(budget.usage().unwrap(), (0, 0));
            client.close();
            server.close().unwrap();
        }
    }

    #[cfg(feature = "ucx")]
    #[test]
    fn completed_puts_keep_snapshots_until_consumption_and_recycle_before_credit() {
        let mut server = crate::transport::Server::start("ucx", "ucx://127.0.0.1:0", 4, 0).unwrap();
        let bytes = 64 * 1024;
        let client = Arc::new(
            Client::new(
                "ucx".into(),
                vec![server.endpoint.clone()],
                2,
                Duration::from_secs(10),
                2,
                4,
                bytes,
            )
            .unwrap(),
        );
        let pool = client.receive_buffers().unwrap();
        for abandon in [false, true] {
            let budget = Budget::new(bytes * 3, 3, 10.0).unwrap();
            let plan = PutPlan::new(
                (0..3).map(|i| format!("k{i}")).collect(),
                "p".into(),
                vec![dense(bytes)],
                None,
                None,
                bytes,
            )
            .unwrap();
            let mut run = PutRun::new(
                client.clone(),
                plan,
                budget.clone(),
                RequestProfile::new(false),
            );
            let mut addresses = vec![];
            for value in 0..3 {
                let seed = pool.take(bytes);
                addresses.push(seed.as_ptr());
                pool.recycle(seed);
                let mut work = run.advance().unwrap().unwrap();
                let mut source = vec![value; bytes];
                let prepared = run.snapshot(&mut work, &[&source]).unwrap();
                source.fill(99);
                run.submit(work, prepared).unwrap();
            }
            let deadline = std::time::Instant::now() + Duration::from_secs(10);
            while !run.pending.iter_mut().all(|p| p.request.probe_ready()) {
                assert!(std::time::Instant::now() < deadline);
                thread::sleep(Duration::from_millis(1));
            }
            assert_eq!(budget.usage().unwrap(), (bytes * 3, 3));
            let held = pool.take(bytes);
            assert!(!addresses.contains(&held.as_ptr()));
            if !abandon {
                for (index, address) in addresses.iter().enumerate() {
                    run.consume().unwrap();
                    let recycled = pool.take(bytes);
                    assert_eq!(recycled.as_ptr(), *address);
                    assert_eq!(budget.usage().unwrap(), (bytes * (2 - index), 2 - index));
                }
                run.finish().unwrap();
            }
            drop(run);
            assert_eq!(budget.usage().unwrap(), (0, 0));
            if abandon {
                let recycled = pool.take(bytes);
                assert_eq!(recycled.as_ptr(), addresses[0]);
            }
        }
        client.close();
        server.close().unwrap();
    }

    #[test]
    fn mixed_rows_keep_original_boundaries_offsets_tags_and_dense_metadata() {
        let keys: Vec<_> = (0..5).map(|i| format!("k{i}")).collect();
        let sizes = vec![0, 2, 1, 5, 0];
        let variable = ColumnLayout {
            name: "ragged".into(),
            kind: "tensor".into(),
            dtype: "uint8".into(),
            layout: RowLayout::Variable {
                shapes: sizes.iter().map(|&n| vec![n]).collect(),
                sizes,
            },
        };
        let tags: Vec<_> = (0..5)
            .map(|i| protocol::map([("row".into(), Value::from(i))]))
            .collect();
        let plan = PutPlan::new(
            keys.clone(),
            "p".into(),
            vec![dense(4), variable],
            Some(tags.clone()),
            None,
            10,
        )
        .unwrap();
        assert_eq!(plan.ranges, [0..2, 2..3, 3..4, 4..5]);
        assert_eq!(plan.weights, [10, 5, 9, 4]);
        assert_eq!(plan.lengths, [20, 8]);
        assert_eq!(
            (0..6)
                .map(|row| plan.offsets[1].at(row))
                .collect::<Vec<_>>(),
            [0, 0, 2, 3, 8, 8]
        );
        for (index, rows) in plan.ranges.iter().enumerate() {
            let request = plan.request(index, trace::context());
            assert_eq!(request.keys, keys[rows.clone()]);
            assert_eq!(request.tags.as_ref().unwrap(), &tags[rows.clone()]);
            assert!(request.fields[0].sizes.repeated().is_some());
            assert_eq!(
                request.fields[0].validate_rows(rows.len()).unwrap(),
                rows.len() * 4
            );
        }
    }

    #[test]
    fn invalid_plans_fail_before_any_submission_and_zero_rows_keep_progress() {
        let keys = vec!["a".into(), "b".into()];
        assert!(PutPlan::new(keys.clone(), "p".into(), vec![dense(4)], None, None, 3).is_err());
        assert!(
            PutPlan::new(
                keys.clone(),
                "p".into(),
                vec![dense(4)],
                None,
                Some(vec![1]),
                4
            )
            .is_err()
        );
        assert!(
            PutPlan::new(
                vec!["a".into(), "a".into()],
                "p".into(),
                vec![dense(1)],
                None,
                None,
                4
            )
            .is_ok()
        );
        assert!(
            PutPlan::new(
                keys.clone(),
                "p".into(),
                vec![dense(usize::MAX)],
                None,
                None,
                4
            )
            .is_err()
        );
        assert!(PutPlan::new(keys.clone(), "p".into(), vec![], None, None, 4).is_err());
        assert!(
            PutPlan::new(
                keys.clone(),
                "p".into(),
                vec![dense(1)],
                Some(vec![Value::Nil; 2]),
                None,
                4
            )
            .is_err()
        );
        let plan = PutPlan::new(keys, "p".into(), vec![dense(0)], None, None, 1).unwrap();
        assert_eq!(plan.ranges.len(), 1);
        assert_eq!(plan.ranges[0], 0..2);
        assert_eq!(plan.weights, [0]);
    }

    #[test]
    fn successful_batch_waits_for_every_installation_before_sequential_get_and_clear() {
        let context = zmq::Context::new();
        let mut endpoints = vec![];
        let mut sockets = vec![];
        for _ in 0..2 {
            let socket = context.socket(zmq::REP).unwrap();
            socket.set_linger(0).unwrap();
            socket.set_rcvtimeo(5000).unwrap();
            socket.set_sndtimeo(5000).unwrap();
            socket.bind("tcp://127.0.0.1:*").unwrap();
            endpoints.push(socket.get_last_endpoint().unwrap().unwrap());
            sockets.push(socket);
        }
        let client = Arc::new(
            Client::new("zmq".into(), endpoints, 1, Duration::from_secs(5), 1, 2, 0).unwrap(),
        );
        let choices: Vec<_> = (0..100).map(|i| format!("k{i}")).collect();
        let placements = client.placements(&choices);
        let mut by_peer: Vec<_> = (0..2)
            .map(|endpoint| {
                choices
                    .iter()
                    .zip(&placements)
                    .filter(move |(_, placement)| **placement == endpoint)
                    .map(|(key, _)| key.clone())
                    .take(2)
            })
            .collect();
        // Both complete row chunks visit both peers, including the last chunk.
        let keys: Vec<_> = (0..4).map(|row| by_peer[row % 2].next().unwrap()).collect();
        let plan = PutPlan::new(keys, "p".into(), vec![dense(4)], None, None, 8).unwrap();
        let budget = Budget::new(16, 2, 5.0).unwrap();
        let mut run = PutRun::new(
            client.clone(),
            plan,
            budget.clone(),
            RequestProfile::new(false),
        );
        let (reached_tx, reached_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let mut release_rx = Some(release_rx);
        let peers: Vec<_> = sockets
            .into_iter()
            .enumerate()
            .map(|(peer, socket)| {
                let gate = if peer == 1 { release_rx.take() } else { None };
                let reached = reached_tx.clone();
                thread::spawn(move || {
                    let service = crate::server::Service::default();
                    let mut written = vec![];
                    for chunk in 0..2 {
                        let packet = socket.recv_multipart(0).unwrap();
                        let request: Request = rmp_serde::from_slice(&packet[0]).unwrap();
                        if chunk == 0
                            && let Some(gate) = &gate
                        {
                            // Deliberately delay installation, not CLEAR. No data
                            // or acknowledgment exists on this peer yet.
                            reached.send(()).unwrap();
                            gate.recv_timeout(Duration::from_secs(5)).unwrap();
                        }
                        let expected = packet[1].clone();
                        assert_eq!(expected, vec![(chunk * 2 + peer + 1) as u8; 4]);
                        let reply = service.handle(packet, None);
                        assert!(
                            rmp_serde::from_slice::<Response>(&reply[0])
                                .unwrap()
                                .error
                                .is_none()
                        );
                        socket
                            .send_multipart(reply.iter().map(|frame| frame.as_ref()), 0)
                            .unwrap();
                        written.push((request, expected));
                    }
                    (service, written)
                })
            })
            .collect();
        let (done_tx, done_rx) = mpsc::channel();
        let (submitted_tx, submitted_rx) = mpsc::channel();
        let worker = thread::spawn(move || {
            let mut source: Vec<_> = (1..=4).flat_map(|value| [value; 4]).collect();
            for _ in 0..2 {
                let mut work = run.advance().unwrap().unwrap();
                let selected = &source[work.ranges[0].clone()];
                let prepared = run.snapshot(&mut work, &[selected]).unwrap();
                run.submit(work, prepared).unwrap();
            }
            source.fill(0); // The network must own completed snapshots.
            submitted_tx.send(()).unwrap();
            assert!(run.advance().unwrap().is_none());
            let result = run.finish().unwrap();
            drop(run);
            done_tx.send(result).unwrap();
        });
        reached_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        submitted_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert!(done_rx.recv_timeout(Duration::from_millis(20)).is_err());
        assert_eq!(budget.usage().unwrap(), (16, 2));
        release_tx.send(()).unwrap();
        let (tags, names) = done_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(tags.len(), 4);
        assert_eq!(names, ["x"]);
        worker.join().unwrap();
        assert_eq!(budget.usage().unwrap(), (0, 0));
        client.close();
        // Only after successful PUT return: read every installed row, then
        // clear it. No concurrent CLEAR/PUT behavior is assumed or exercised.
        for peer in peers {
            let (service, written) = peer.join().unwrap();
            for (mut request, expected) in written {
                request.fields.clear();
                request.op = "get".into();
                let get = service.handle(vec![rmp_serde::to_vec_named(&request).unwrap()], None);
                assert!(
                    rmp_serde::from_slice::<Response>(&get[0])
                        .unwrap()
                        .error
                        .is_none()
                );
                assert_eq!(get[1].as_ref(), expected);
                request.op = "clear".into();
                let clear = service.handle(vec![rmp_serde::to_vec_named(&request).unwrap()], None);
                assert!(
                    rmp_serde::from_slice::<Response>(&clear[0])
                        .unwrap()
                        .error
                        .is_none()
                );
                request.op = "exists".into();
                let exists = service.handle(vec![rmp_serde::to_vec_named(&request).unwrap()], None);
                let response: Response = rmp_serde::from_slice(&exists[0]).unwrap();
                assert!(response.error.is_none());
                assert_eq!(response.data, protocol::map([]));
            }
        }
    }

    #[test]
    fn failed_first_chunk_drains_the_other_peer_before_returning_its_credit() {
        let context = zmq::Context::new();
        let mut endpoints = vec![];
        let mut sockets = vec![];
        for _ in 0..2 {
            let socket = context.socket(zmq::REP).unwrap();
            socket.set_linger(0).unwrap();
            socket.set_rcvtimeo(2000).unwrap();
            socket.set_sndtimeo(2000).unwrap();
            socket.bind("tcp://127.0.0.1:*").unwrap();
            endpoints.push(socket.get_last_endpoint().unwrap().unwrap());
            sockets.push(socket);
        }
        let client = Arc::new(
            Client::new("zmq".into(), endpoints, 1, Duration::from_secs(2), 1, 4, 0).unwrap(),
        );
        let choices: Vec<_> = (0..100).map(|i| format!("k{i}")).collect();
        let placements = client.placements(&choices);
        let keys: Vec<_> = (0..2)
            .map(|endpoint| {
                choices[placements.iter().position(|&p| p == endpoint).unwrap()].clone()
            })
            .collect();
        let plan = PutPlan::new(keys, "p".into(), vec![dense(4)], None, None, 4).unwrap();
        let budget = Budget::new(8, 2, 2.0).unwrap();
        let mut run = PutRun::new(
            client.clone(),
            plan,
            budget.clone(),
            RequestProfile::new(false),
        );
        let (started_tx, started_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let (both_submitted_tx, both_submitted_rx) = mpsc::channel();
        let slow = sockets.pop().unwrap();
        let slow_peer = thread::spawn(move || {
            let frames = slow.recv_multipart(0).unwrap();
            let request: Request = rmp_serde::from_slice(&frames[0]).unwrap();
            assert_eq!(frames[1], [5, 6, 7, 8]);
            started_tx.send(()).unwrap();
            release_rx.recv_timeout(Duration::from_secs(2)).unwrap();
            let response = Response {
                keys: request.keys,
                tags: vec![Value::Map(vec![])],
                data: protocol::strings(["x".into()]),
                ..Default::default()
            };
            slow.send_multipart(protocol::reply::<Vec<u8>>(response, vec![]), 0)
                .unwrap();
        });
        let fast = sockets.pop().unwrap();
        let fast_peer = thread::spawn(move || {
            assert_eq!(fast.recv_multipart(0).unwrap()[1], [1, 2, 3, 4]);
            both_submitted_rx
                .recv_timeout(Duration::from_secs(2))
                .unwrap();
            fast.send_multipart(protocol::error::<Vec<u8>>("injected peer failure"), 0)
                .unwrap();
        });
        let (done_tx, done_rx) = mpsc::channel();
        let worker = thread::spawn(move || {
            let mut source = [1, 2, 3, 4, 5, 6, 7, 8];
            for _ in 0..2 {
                let mut work = run.advance().unwrap().unwrap();
                let selected = &source[work.ranges[0].clone()];
                let prepared = run.snapshot(&mut work, &[selected]).unwrap();
                run.submit(work, prepared).unwrap();
            }
            both_submitted_tx.send(()).unwrap();
            source.fill(0);
            let error = run.advance().err().unwrap();
            drop(run);
            done_tx.send(error).unwrap();
        });
        started_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        assert!(done_rx.recv_timeout(Duration::from_millis(20)).is_err());
        assert!(budget.usage().unwrap().0 >= 4);
        release_tx.send(()).unwrap();
        assert!(
            done_rx
                .recv_timeout(Duration::from_secs(2))
                .unwrap()
                .contains("injected peer failure")
        );
        worker.join().unwrap();
        fast_peer.join().unwrap();
        slow_peer.join().unwrap();
        assert_eq!(budget.usage().unwrap(), (0, 0));
        client.close();
    }
}
