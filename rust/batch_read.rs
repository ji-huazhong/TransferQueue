// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

//! One native GET layout/plan, retained through all bounded chunk executions.
use crate::{
    Result,
    batch_budget::{Budget, Permit},
    output::{BatchOutput, ReadError, WriteGrant},
    output_allocation::OutputColumn,
    protocol::{self, ColumnLayout, Field, Packet, Request},
    read_plan,
    routing::Client,
    row_values::RowValues,
    trace,
};
use std::{
    collections::{BTreeSet, VecDeque},
    ops::Range,
    sync::{Arc, Mutex, OnceLock},
};

enum DirectState {
    Pending,
    Reading,
    Complete(Packet),
    Failed,
    Published,
}

enum Destination {
    Direct(Mutex<DirectState>),
    Mapped(Arc<BatchOutput>),
    Columns {
        // Each existing column group owns a complete independent output. A
        // finished group can transfer ownership while other groups still write;
        // no new partial-initialization or raw-pointer read authority is needed.
        groups: Vec<ColumnGroup>,
        publication: Mutex<()>,
    },
}

struct ColumnGroup {
    fields: Range<usize>,
    output: OnceLock<Result<Arc<BatchOutput>>>,
}

impl ColumnGroup {
    fn output(&self) -> Result<&Arc<BatchOutput>> {
        self.output
            .get()
            .ok_or("read batch group is incomplete")?
            .as_ref()
            .map_err(Clone::clone)
    }
}

/// Keep neighboring fields together while balancing payload across the existing
/// owner budget. Contiguous groups can coalesce ranges in shared source slabs;
/// a largest-column-first scatter would destroy that opportunity. The minimax
/// partition costs O(columns * log(total bytes)), with no payload inspection.
fn column_groups(sizes: &[usize], owners: usize) -> Result<Vec<Range<usize>>> {
    if sizes.is_empty() || owners == 0 {
        return Err("column grouping requires fields and owners".into());
    }
    // Empty fields still carry validation work and must be covered once.
    let sizes: Vec<_> = sizes.iter().map(|&size| size.max(1)).collect();
    let count = owners.min(sizes.len());
    let mut low = *sizes.iter().max().unwrap();
    let mut high = sizes
        .iter()
        .try_fold(0usize, |sum, &n| sum.checked_add(n))
        .ok_or("column grouping byte overflow")?;
    while low < high {
        let capacity = low + (high - low) / 2;
        let (mut groups, mut used) = (1, 0);
        for &size in &sizes {
            if size > capacity - used {
                groups += 1;
                used = 0;
            }
            used += size;
        }
        if groups <= count {
            high = capacity;
        } else {
            low = capacity + 1;
        }
    }
    let (mut start, mut used) = (0, 0);
    let mut groups = Vec::with_capacity(count);
    for (index, &size) in sizes.iter().enumerate() {
        // Reserve at least one column for each remaining group, including an
        // all-empty batch. Neither gaps nor duplicated columns are permitted.
        if index > start && (size > low - used || sizes.len() - index == count - groups.len() - 1) {
            groups.push(start..index);
            start = index;
            used = 0;
        }
        used += size;
    }
    groups.push(start..sizes.len());
    Ok(groups)
}

fn output_groups(fields: &[Field], sizes: &[usize], owners: usize) -> Result<Vec<Range<usize>>> {
    let mut groups = Vec::new();
    for range in column_groups(sizes, owners)? {
        let mut start = range.start;
        // Object materialization can overlap other reads as soon as one column
        // completes. Tensor neighbors retain their contiguous transfer groups.
        for index in range.clone() {
            if fields[index].kind == "object" {
                if start < index {
                    groups.push(start..index);
                }
                groups.push(index..index + 1);
                start = index + 1;
            }
        }
        if start < range.end {
            groups.push(start..range.end);
        }
    }
    Ok(groups)
}

pub struct ReadBatch {
    pid: u32,
    request: Request,
    keys: Vec<String>,
    fields: Vec<Field>,
    order: Vec<usize>,
    // Only index/weight cross into the existing Python admission scheduler.
    weights: Vec<usize>,
    limit: usize,
    ranges: Vec<(usize, usize)>,
    destination: Destination,
    lease: Option<Arc<crate::routing::ReadLease>>,
    sources: Vec<(Arc<crate::routing::ReadLease>, Vec<usize>)>,
}

struct PendingChunk {
    // Drain writes before returning credit, on success, error and unwind.
    request: crate::routing::PendingRead,
    _permit: Permit,
    context: trace::Context,
    index: usize,
}

impl ReadBatch {
    /// Merge immutable source rows into independent final column groups. The
    /// ordinary completion/decoder path can publish one group while others write.
    pub fn merge(batches: &[&Self], positions: &[Vec<usize>], client: &Client) -> Result<Self> {
        client.check_process()?;
        if batches.is_empty() || !client.direct_rma {
            return Err("merged reads require direct RMA batches".into());
        }
        let (keys, fields, _, _) = Self::merged_layout(batches, positions)?;
        let sizes = fields
            .iter()
            .map(|field| field.validate_rows(keys.len()))
            .collect::<Result<Vec<_>>>()?;
        let groups = output_groups(&fields, &sizes, client.read_parallelism())?;
        let sources = batches
            .iter()
            .zip(positions)
            .map(|(batch, positions)| {
                Ok((
                    Arc::clone(
                        batch
                            .lease
                            .as_ref()
                            .ok_or("merged read requires source snapshots")?,
                    ),
                    positions.clone(),
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        let limit = batches.iter().map(|b| b.limit).min().unwrap();
        let window = client
            .read_window_bytes()
            .map_or(limit, |n| limit.min(n.get()));
        Ok(Self {
            pid: std::process::id(),
            request: batches[0].request.clone(),
            order: (0..keys.len()).collect(),
            ranges: vec![(0, keys.len()); groups.len()],
            weights: groups
                .iter()
                .map(|group| {
                    sizes[group.clone()]
                        .iter()
                        .sum::<usize>()
                        .min(window)
                        .max(1)
                })
                .collect(),
            keys,
            fields,
            limit,
            destination: Destination::Columns {
                groups: groups
                    .into_iter()
                    .map(|fields| ColumnGroup {
                        fields,
                        output: OnceLock::new(),
                    })
                    .collect(),
                publication: Mutex::new(()),
            },
            lease: None,
            sources,
        })
    }

    /// Plan the final row order without changing any source lease, admission
    /// plan or compact receive allocation.
    pub fn merged_output(
        batches: &[&Self],
        positions: &[Vec<usize>],
    ) -> Result<(Arc<BatchOutput>, Vec<u8>)> {
        let (keys, fields, ranges, order) = Self::merged_layout(batches, positions)?;
        let schema = batches[0].export_schema(&fields)?;
        let output = Arc::new(BatchOutput::mapped(keys, fields, ranges, Some(order))?);
        Ok((output, schema))
    }

    fn merged_layout(
        batches: &[&Self],
        positions: &[Vec<usize>],
    ) -> Result<(Vec<String>, Vec<Field>, Vec<(usize, usize)>, Vec<usize>)> {
        if batches.is_empty() || batches.len() != positions.len() {
            return Err("read batches and positions must be nonempty and aligned".into());
        }
        let count = batches.iter().map(|b| b.keys.len()).sum();
        let order: Vec<_> = positions.iter().flatten().copied().collect();
        crate::read_plan::validate_order(&order, count)?;
        let mut keys = vec![String::new(); count];
        let mut fields = batches[0].fields.clone();
        let mut sources = vec![(0, 0); count];
        let mut ranges = Vec::with_capacity(batches.len());
        let mut start = 0;
        for (index, (batch, rows)) in batches.iter().zip(positions).enumerate() {
            batch.check_process()?;
            match &batch.destination {
                Destination::Direct(state) => {
                    if !matches!(
                        *state.lock().map_err(|_| "read batch state poisoned")?,
                        DirectState::Pending
                    ) {
                        return Err("read batch has already started".into());
                    }
                }
                Destination::Mapped(output) => output.check_pending()?,
                Destination::Columns { groups, .. } => {
                    for group in groups {
                        if group.output.get().is_some() {
                            group.output()?.check_pending()?;
                        }
                    }
                }
            }
            if rows.len() != batch.keys.len() {
                return Err("read batch positions do not match keys".into());
            }
            if batch.fields.len() != fields.len()
                || batch
                    .fields
                    .iter()
                    .zip(&fields)
                    .any(|(a, b)| a.name != b.name || a.kind != b.kind || a.dtype != b.dtype)
            {
                return Err("incompatible read batch fields".into());
            }
            for (local, &row) in rows.iter().enumerate() {
                keys[row] = batch.keys[local].clone();
                sources[row] = (index, local);
            }
            ranges.push((start, start + rows.len()));
            start += rows.len();
        }
        for (column, field) in fields.iter_mut().enumerate() {
            field.shapes = RowValues::from_refs(
                sources
                    .iter()
                    .map(|&(index, row)| &batches[index].fields[column].shapes[row]),
            );
            field.sizes = RowValues::from_refs(
                sources
                    .iter()
                    .map(|&(index, row)| &batches[index].fields[column].sizes[row]),
            );
            if field.kind == "tensor"
                && field
                    .shapes
                    .iter()
                    .any(|shape| shape.get(1..) != field.shapes[0].get(1..))
            {
                return Err("incompatible read batch fields".into());
            }
        }
        Ok((keys, fields, ranges, order))
    }

    pub fn execute_into(
        &self,
        output: &Arc<BatchOutput>,
        index: usize,
        client: &Client,
        budget: Option<&Arc<Budget>>,
    ) -> std::result::Result<(), ReadError> {
        let grant = output.begin(index, &self.keys)?;
        let copy = |grant: WriteGrant, fields: &[Field], columns: Vec<OutputColumn>| {
            let response = protocol::Response {
                keys: self.keys.clone(),
                fields: fields.to_vec(),
                ..Default::default()
            };
            let reply = (
                (0..self.keys.len()).collect(),
                response,
                columns.iter().map(|column| &column[..]).collect(),
            );
            grant.write(&[reply], client.copy_executor())
        };
        if let (Destination::Columns { groups, .. }, Some(budget)) = (&self.destination, budget) {
            let columns: Vec<_> = groups
                .iter()
                .map(|group| group.fields.clone().collect())
                .collect();
            let mut grants: Vec<_> = grant
                .split_by(&[(0..self.keys.len()).collect()], &columns)?
                .into_iter()
                .map(Some)
                .collect();
            // Consume each completed group while its credit is still held.
            // Compact receive columns can drop before later groups finish.
            self.execute_all_with(client, budget, |index| {
                let (fields, columns) = self.finish_group_columns(index)?;
                let grant = grants[index]
                    .take()
                    .ok_or("read group already assembled".to_string())?;
                copy(grant, fields, columns)
            })
        } else {
            match budget {
                Some(budget) => self.execute_all(client, budget)?,
                None => {
                    for index in 0..self.group_count() {
                        self.execute(client, index)?;
                    }
                }
            }
            copy(grant, &self.fields, self.finish_columns()?)
        }
    }

    pub fn prepare(
        client: &Arc<Client>,
        keys: Vec<String>,
        partition: String,
        select_fields: Option<Vec<String>>,
        limit: usize,
    ) -> std::result::Result<Self, ReadError> {
        client.check_process()?;
        if keys.is_empty()
            || keys.iter().any(String::is_empty)
            || limit == 0
            || limit > protocol::MAX_BYTES / 2
        {
            return Err("invalid read batch keys or chunk limit".to_string().into());
        }
        let mut request = Request {
            version: protocol::VERSION,
            op: "layout".into(),
            partition,
            keys,
            fields: vec![],
            select_fields,
            tags: None,
            callback: None,
            parser_args: None,
            finalize: true,
            compact_fields: true,
            read_lease: None,
            trace: None,
            ..Default::default()
        };
        let layout = trace::Span::new("batch_read.layout", 0);
        let mut lease = None;
        let result = if client.direct_rma {
            client.begin_read(&request).map(|(response, owner)| {
                lease = Some(Arc::new(owner));
                (response, vec![])
            })
        } else {
            client.read_owned(&request)
        };
        layout.finish(i32::from(result.is_err()));
        let (response, payload) = result?;
        if !payload.is_empty() || response.fields.is_empty() {
            return Err("invalid layout response".to_string().into());
        }
        let planning = trace::Span::new("batch_read.plan", 0);
        let fields = response.fields;
        let names: BTreeSet<_> = fields.iter().map(|f| &f.name).collect();
        if fields.len() >= protocol::MAX_FRAMES
            || names.len() != fields.len()
            || names.iter().any(|n| n.is_empty())
        {
            return Err("invalid read batch fields".to_string().into());
        }
        let field_bytes = fields
            .iter()
            .map(|f| f.validate_rows(request.keys.len()))
            .collect::<Result<Vec<_>>>()?;
        let total = field_bytes.iter().try_fold(0usize, |n, &size| {
            n.checked_add(size)
                .ok_or_else(|| "read batch size overflow".to_string())
        })?;
        request.op = "get".into();
        request.select_fields = Some(fields.iter().map(|f| f.name.clone()).collect());
        let (order, ranges, destination) = if client.direct_rma {
            let count = request.keys.len();
            let groups: Vec<_> = output_groups(&fields, &field_bytes, client.read_parallelism())?
                .into_iter()
                .map(|fields| ColumnGroup {
                    fields,
                    output: OnceLock::new(),
                })
                .collect();
            (
                (0..count).collect(),
                vec![(0, count); groups.len()],
                Destination::Columns {
                    groups,
                    publication: Mutex::new(()),
                },
            )
        } else if total <= limit {
            // Keep a one-chunk result in its existing owned buffers. Reordering
            // would introduce an otherwise unnecessary final payload copy.
            (
                (0..request.keys.len()).collect(),
                vec![(0, request.keys.len())],
                Destination::Direct(Mutex::new(DirectState::Pending)),
            )
        } else {
            let plan = read_plan::plan(&fields, request.keys.len(), response.read_groups, limit)
                .map_err(ReadError::Response)?;
            let output = BatchOutput::mapped(
                request.keys.clone(),
                fields.clone(),
                plan.ranges.clone(),
                Some(plan.order.clone()),
            )?;
            (
                plan.order,
                plan.ranges,
                Destination::Mapped(Arc::new(output)),
            )
        };
        let weights = if let Destination::Columns { groups, .. } = &destination {
            // Credit covers the owner Read window, capped by the admission
            // granule. Output columns, including temporary assembly inputs,
            // are owned separately and can be larger than this credit.
            let limit = client
                .read_window_bytes()
                .map_or(limit, |n| limit.min(n.get()));
            groups
                .iter()
                .map(|group| {
                    field_bytes[group.fields.clone()]
                        .iter()
                        .sum::<usize>()
                        .min(limit)
                        .max(1)
                })
                .collect()
        } else {
            ranges
                .iter()
                .map(|&(start, stop)| {
                    order[start..stop]
                        .iter()
                        .map(|&row| fields.iter().map(|f| f.sizes[row]).sum::<usize>())
                        .sum()
                })
                .collect()
        };
        let keys = std::mem::take(&mut request.keys);
        planning.finish(0);
        Ok(Self {
            pid: std::process::id(),
            request,
            keys,
            fields,
            order,
            weights,
            limit,
            ranges,
            destination,
            lease,
            sources: vec![],
        })
    }

    fn check_process(&self) -> Result<()> {
        if self.pid != std::process::id() {
            return Err("read batch cannot be used after fork".into());
        }
        Ok(())
    }

    pub fn plans(&self) -> Result<Vec<(usize, usize, usize)>> {
        self.check_process()?;
        Ok(self
            .weights
            .iter()
            .enumerate()
            .map(|(i, &weight)| (i, i + 1, weight))
            .collect())
    }

    fn request(&self, index: usize) -> Result<Request> {
        self.check_process()?;
        let &(start, stop) = self
            .ranges
            .get(index)
            .ok_or_else(|| "invalid read batch chunk".to_string())?;
        let mut request = self.request.clone();
        request.keys = self.order[start..stop]
            .iter()
            .map(|&row| self.keys[row].clone())
            .collect();
        Ok(request)
    }

    fn prepare_chunk(
        &self,
        client: &Client,
        index: usize,
    ) -> std::result::Result<crate::routing::PreparedRead, ReadError> {
        let mut request = self.request(index)?;
        let grant = match &self.destination {
            Destination::Columns { groups, .. } => {
                let group = &groups[index];
                request.select_fields = Some(
                    self.fields[group.fields.clone()]
                        .iter()
                        .map(|field| field.name.clone())
                        .collect(),
                );
                // Allocate only after admission, so a completed group's bytes
                // can serve later work through the existing client cache.
                group
                    .output
                    .get_or_init(|| {
                        BatchOutput::receive(
                            self.keys.clone(),
                            self.fields[group.fields.clone()].to_vec(),
                            // Merged columns are the final result, outside the
                            // compact receive cache just as in mapped output.
                            if self.sources.is_empty() {
                                client.receive_buffers()
                            } else {
                                None
                            },
                        )
                        .map(Arc::new)
                    })
                    .as_ref()
                    .map_err(Clone::clone)?
                    .begin(0, &request.keys)?
            }
            Destination::Mapped(output) => output.begin(index, &request.keys)?,
            Destination::Direct(_) => {
                return Err("direct read has no output grant".to_string().into());
            }
        };
        let prepared = if self.sources.is_empty() {
            client.prepare_read(&request, grant, self.lease.as_deref())?
        } else {
            let sources: Vec<_> = self
                .sources
                .iter()
                .map(|(lease, rows)| (lease.as_ref(), rows.as_slice()))
                .collect();
            client.prepare_merged_read(&sources, request.select_fields.unwrap(), grant)?
        };
        Ok(if client.direct_rma {
            prepared.with_read_bytes(std::num::NonZeroUsize::new(self.weights[index]).unwrap())
        } else {
            prepared
        })
    }

    /// Plan one credit-bounded window, then submit to the existing I/O owners.
    /// No Python task or new execution pool is needed for an ordinary GET.
    pub fn execute_all(
        &self,
        client: &Client,
        budget: &Arc<Budget>,
    ) -> std::result::Result<(), ReadError> {
        self.execute_all_with(client, budget, |_| Ok(()))
    }

    /// Completion runs on the submitting caller, after all writers of this
    /// group have drained. Other admitted I/O owners keep progressing. Keep
    /// credit until consumption completes, so a slow decoder applies backpressure.
    pub fn execute_all_with(
        &self,
        client: &Client,
        budget: &Arc<Budget>,
        mut completed: impl FnMut(usize) -> std::result::Result<(), ReadError>,
    ) -> std::result::Result<(), ReadError> {
        self.check_process()?;
        client.check_process()?;
        if matches!(&self.destination, Destination::Direct(_)) {
            let _permit = budget
                .reserve(self.weights[0], true)?
                .ok_or("read admission made no progress".to_string())?;
            self.execute(client, 0)?;
            return completed(0);
        }
        let completion = self
            .has_column_groups()
            .then(|| Arc::new(crate::client::CompletionSignal::default()));
        let origin = trace::context();
        let execution_order = self.decode_order();
        let mut next = 0;
        let mut pending = VecDeque::<PendingChunk>::new();
        while next < self.weights.len() || !pending.is_empty() {
            let mut prepared = vec![];
            {
                let _planning = trace::Span::new("batch_read.prepare_window", 0);
                while next < self.weights.len() {
                    let index = execution_order[next];
                    let Some(permit) = budget.reserve(
                        self.weights[index],
                        pending.is_empty() && prepared.is_empty(),
                    )?
                    else {
                        break;
                    };
                    let mut context = origin;
                    context.0[3] = index as u64;
                    let _context = trace::enter(context);
                    prepared.push((self.prepare_chunk(client, index)?, permit, context, index));
                    next += 1;
                }
            }
            for (prepared, permit, context, index) in prepared {
                let _context = trace::enter(context);
                pending.push_back(PendingChunk {
                    request: client.submit_read_notified(prepared, completion.clone())?,
                    _permit: permit,
                    context,
                    index,
                });
            }
            if pending.is_empty() {
                return Err("read admission made no progress".to_string().into());
            }
            // Scan in decode priority, but never let an unfinished large group
            // block a smaller sealed group. Sleeping uses batch-local completion
            // notifications, not polling or extra waiter threads.
            let position = if let Some(signal) = &completion {
                let _waiting = trace::Span::new("batch_read.await_ready_group", 0);
                signal.wait(|| {
                    pending
                        .iter_mut()
                        .position(|chunk| chunk.request.probe_ready())
                })?
            } else {
                0 // Row-mapped paths retain their prior FIFO behavior.
            };
            let chunk = pending.remove(position).unwrap();
            let _context = trace::enter(chunk.context);
            if let Err(error) = chunk.request.wait() {
                // Preserve submission-order network error precedence even if a
                // later group completes first. Drain all already submitted work;
                // no additional groups or decoder callbacks start after failure.
                let priority = |index| execution_order.iter().position(|&i| i == index).unwrap();
                let mut first = (priority(chunk.index), error);
                for other in pending {
                    if let Err(error) = other.request.wait() {
                        let order = priority(other.index);
                        if order < first.0 {
                            first = (order, error);
                        }
                    }
                }
                return Err(first.1);
            }
            completed(chunk.index)?;
        }
        Ok(())
    }

    fn decode_order(&self) -> Vec<usize> {
        let mut order: Vec<_> = (0..self.weights.len()).collect();
        if let Destination::Columns { groups, .. } = &self.destination {
            // Object columns must materialize Python values; tensor columns
            // can wrap a completed allocation. Start this CPU tail early while
            // other owners progress. Preserve contiguous source groups and
            // the original output positions; no workload/device-name dispatch.
            order.sort_by_key(|&index| {
                !self.fields[groups[index].fields.clone()]
                    .iter()
                    .any(|field| field.kind == "object")
            });
        }
        order
    }

    pub fn group_count(&self) -> usize {
        self.weights.len()
    }

    pub fn execute(&self, client: &Client, index: usize) -> std::result::Result<(), ReadError> {
        self.check_process()?;
        client.check_process()?;
        match &self.destination {
            Destination::Columns { .. } | Destination::Mapped(_) => client
                .submit_read(self.prepare_chunk(client, index)?)?
                .wait(),
            Destination::Direct(state) => {
                let request = self.request(index)?;
                {
                    let mut state = state
                        .lock()
                        .map_err(|_| "read batch state poisoned".to_string())?;
                    if !matches!(*state, DirectState::Pending) {
                        return Err("read batch chunk already claimed".to_string().into());
                    }
                    *state = DirectState::Reading;
                }
                let result = client.read_owned(&request).and_then(|(response, payload)| {
                    if response.keys != request.keys
                        || response.fields != self.fields
                        || payload.len() != self.fields.len()
                    {
                        return Err("payload layout changed during batch GET".to_string().into());
                    }
                    for (field, bytes) in self.fields.iter().zip(&payload) {
                        if field.validate_rows(request.keys.len())? != bytes.len() {
                            return Err("invalid storage payload length".to_string().into());
                        }
                    }
                    Ok(payload)
                });
                let mut state = state
                    .lock()
                    .map_err(|_| "read batch state poisoned".to_string())?;
                match result {
                    Ok(payload) => {
                        *state = DirectState::Complete(payload);
                        Ok(())
                    }
                    Err(error) => {
                        *state = DirectState::Failed;
                        Err(error)
                    }
                }
            }
        }
    }

    pub fn finish(&self) -> Result<(Vec<u8>, Vec<OutputColumn>)> {
        let payload = self.finish_columns()?;
        Ok((self.export_schema(&self.fields)?, payload))
    }

    fn finish_columns(&self) -> Result<Vec<OutputColumn>> {
        self.check_process()?;
        let payload = match &self.destination {
            Destination::Mapped(output) => output.finish()?,
            Destination::Columns {
                groups,
                publication,
                ..
            } => {
                let _publication = publication
                    .lock()
                    .map_err(|_| "read batch publication poisoned")?;
                // Check every group first: a premature finish must not consume
                // the earlier groups and prevent a later successful finish.
                for group in groups {
                    group.output()?.check_finished()?;
                }
                let mut payload = Vec::with_capacity(self.fields.len());
                for group in groups {
                    payload.extend(group.output()?.finish()?);
                }
                payload
            }
            Destination::Direct(state) => {
                let mut state = state.lock().map_err(|_| "read batch state poisoned")?;
                if !matches!(*state, DirectState::Complete(_)) {
                    return Err("read batch is incomplete, failed or already published".into());
                }
                let DirectState::Complete(payload) =
                    std::mem::replace(&mut *state, DirectState::Published)
                else {
                    unreachable!()
                };
                payload.into_iter().map(OutputColumn::from).collect()
            }
        };
        self.release_lease()?;
        Ok(payload)
    }

    pub fn has_column_groups(&self) -> bool {
        matches!(&self.destination, Destination::Columns { .. })
    }

    pub fn finish_group(&self, index: usize) -> Result<(Vec<u8>, Vec<OutputColumn>)> {
        let (fields, payload) = self.finish_group_columns(index)?;
        Ok((self.export_schema(fields)?, payload))
    }

    fn finish_group_columns(&self, index: usize) -> Result<(&[Field], Vec<OutputColumn>)> {
        self.check_process()?;
        let Destination::Columns {
            groups,
            publication,
        } = &self.destination
        else {
            return Err("read batch has no independent column groups".into());
        };
        let _publication = publication
            .lock()
            .map_err(|_| "read batch publication poisoned")?;
        let group = groups.get(index).ok_or("invalid read batch group")?;
        let payload = group.output()?.finish()?;
        Ok((&self.fields[group.fields.clone()], payload))
    }

    pub fn release_lease(&self) -> Result<()> {
        let mut result = Ok(());
        for lease in self
            .lease
            .iter()
            .chain(self.sources.iter().map(|(lease, _)| lease))
        {
            result = result.and(lease.release());
        }
        result
    }

    fn export_schema(&self, fields: &[Field]) -> Result<Vec<u8>> {
        let schema = trace::Span::new("batch_read.export_schema", 0);
        let fields: Vec<_> = fields
            .iter()
            .cloned()
            .map(ColumnLayout::from_field)
            .collect();
        let encoded = rmp_serde::to_vec_named(&fields).map_err(|e| e.to_string())?;
        schema.finish(0);
        Ok(encoded)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    include!("../scripts/diagnostics/get_layout_probe.rs");
    use crate::protocol::Response;
    use std::{sync::mpsc, thread, time::Duration};

    #[test]
    fn read_groups_borrow_cached_storage_only_when_prepared() {
        let client = Client::new(
            "ucx".into(),
            vec!["ucx://127.0.0.1:1".into()],
            1,
            Duration::from_secs(1),
            1,
            1,
            64,
        )
        .unwrap();
        let pool = client.receive_buffers().unwrap();
        let cached = Vec::with_capacity(64);
        let address = cached.as_ptr();
        pool.recycle(cached);
        let batch = ReadBatch {
            pid: std::process::id(),
            request: serde_json::from_value(serde_json::json!({
                "version":protocol::VERSION,"op":"get","partition":"p","keys":[]
            }))
            .unwrap(),
            keys: vec!["key".into()],
            fields: ["a", "b"]
                .into_iter()
                .map(|name| Field {
                    name: name.into(),
                    kind: "tensor".into(),
                    dtype: "uint8".into(),
                    shapes: vec![vec![64]].into(),
                    sizes: vec![64].into(),
                })
                .collect(),
            order: vec![0],
            weights: vec![64; 2],
            limit: 64,
            ranges: vec![(0, 1); 2],
            destination: Destination::Columns {
                groups: (0..2)
                    .map(|index| ColumnGroup {
                        fields: index..index + 1,
                        output: OnceLock::new(),
                    })
                    .collect(),
                publication: Mutex::new(()),
            },
            lease: None,
            sources: vec![],
        };
        let (output, _) = ReadBatch::merged_output(&[&batch], &[vec![0]]).unwrap();
        assert!(batch.finish().is_err());
        let cached = pool.take(64);
        assert_eq!(cached.as_ptr(), address);
        pool.recycle(cached);
        let prepared = batch.prepare_chunk(&client, 0).unwrap();
        let Destination::Columns { groups, .. } = &batch.destination else {
            unreachable!()
        };
        assert!(groups[0].output.get().is_some());
        assert!(groups[1].output.get().is_none());
        assert!(batch.prepare_chunk(&client, 0).is_err());
        drop(prepared); // No I/O was submitted; its failed grant must not publish.
        assert!(batch.finish().is_err());
        assert!(output.finish().is_err());
        drop(batch);
        let returned = pool.take(64);
        assert_eq!(returned.as_ptr(), address);
        assert!(returned.is_empty());
    }

    #[test]
    fn completed_column_group_is_owned_while_later_group_still_writes() {
        check_early_group(false, false, false);
    }

    #[test]
    fn object_group_is_consumed_before_earlier_tensor_group_finishes() {
        check_early_group(true, false, false);
    }

    #[test]
    fn completed_later_group_is_consumed_while_first_submitted_group_is_blocked() {
        check_early_group(false, true, false);
    }

    #[test]
    fn assembly_releases_completed_receive_group_while_another_reply_is_blocked() {
        check_early_group(false, true, true);
    }

    fn check_early_group(object_first: bool, reverse_completion: bool, assemble: bool) {
        let context = zmq::Context::new();
        let socket = context.socket(zmq::ROUTER).unwrap();
        socket.set_linger(0).unwrap();
        socket.set_rcvtimeo(5000).unwrap();
        socket.set_sndtimeo(5000).unwrap();
        socket.bind("tcp://127.0.0.1:*").unwrap();
        let client = Arc::new(
            Client::new(
                "zmq".into(),
                vec![socket.get_last_endpoint().unwrap().unwrap()],
                2,
                Duration::from_secs(5),
                2,
                2,
                0,
            )
            .unwrap(),
        );
        let keys = vec!["repeat".to_string(), "repeat".to_string()];
        let mut fields: Vec<_> = ["a", "b"]
            .into_iter()
            .map(|name| Field {
                name: name.into(),
                kind: "tensor".into(),
                dtype: "uint8".into(),
                shapes: vec![vec![2]; 2].into(),
                sizes: vec![2; 2].into(),
            })
            .collect();
        if object_first {
            fields[1].kind = "object".into();
            fields[1].dtype = "msgpack".into();
            fields[1].shapes = vec![vec![]; 2].into();
        }
        let outputs: Vec<_> = fields
            .iter()
            .map(|field| {
                Arc::new(BatchOutput::new(keys.clone(), vec![field.clone()], vec![(0, 2)]).unwrap())
            })
            .collect();
        let batch = ReadBatch {
            pid: std::process::id(),
            request: serde_json::from_value(serde_json::json!({
                "version":protocol::VERSION,"op":"get","partition":"p","keys":[]
            }))
            .unwrap(),
            keys,
            fields: fields.clone(),
            order: vec![0, 1],
            weights: vec![4, 4],
            limit: 4,
            ranges: vec![(0, 2); 2],
            destination: Destination::Columns {
                groups: outputs
                    .into_iter()
                    .enumerate()
                    .map(|(index, output)| ColumnGroup {
                        fields: index..index + 1,
                        output: OnceLock::from(Ok(output)),
                    })
                    .collect(),
                publication: Mutex::new(()),
            },
            lease: None,
            sources: vec![],
        };
        let order = batch.decode_order();
        assert_eq!(order, if object_first { vec![1, 0] } else { vec![0, 1] });
        let completion_order = if reverse_completion {
            vec![order[1], order[0]]
        } else {
            order
        };
        let first = completion_order[0];
        let Destination::Columns { groups, .. } = &batch.destination else {
            unreachable!()
        };
        let first_allocations = groups[first].output().unwrap().weak_allocations();
        let (consumed_tx, consumed_rx) = mpsc::channel();
        let peer = thread::spawn(move || {
            let mut packets = vec![
                socket.recv_multipart(0).unwrap(),
                socket.recv_multipart(0).unwrap(),
            ];
            packets.sort_by_key(|packet| {
                let request: Request = rmp_serde::from_slice(&packet[2]).unwrap();
                let name = request.select_fields.unwrap()[0].clone();
                name != fields[first].name
            });
            for (position, packet) in packets.into_iter().enumerate() {
                if position == 1 {
                    if assemble {
                        let deadline = std::time::Instant::now() + Duration::from_secs(5);
                        while first_allocations
                            .iter()
                            .any(|allocation| allocation.upgrade().is_some())
                        {
                            assert!(
                                std::time::Instant::now() < deadline,
                                "receive group retained while waiting for another reply"
                            );
                            thread::sleep(Duration::from_millis(1));
                        }
                    } else {
                        consumed_rx.recv_timeout(Duration::from_secs(5)).unwrap();
                    }
                }
                let index = completion_order[position];
                let request: Request = rmp_serde::from_slice(&packet[2]).unwrap();
                let response = Response {
                    keys: request.keys,
                    fields: vec![fields[index].clone()],
                    ..Default::default()
                };
                let mut frames = packet[..2].to_vec();
                frames.push(rmp_serde::to_vec_named(&response).unwrap());
                frames.push(vec![index as u8 + 1; 4]);
                socket.send_multipart(frames, 0).unwrap();
            }
        });
        let budget = Budget::new(8, 2, 5.0).unwrap();
        if assemble {
            let (output, _) = ReadBatch::merged_output(&[&batch], &[vec![1, 0]]).unwrap();
            batch
                .execute_into(&output, 0, &client, Some(&budget))
                .unwrap();
            let columns = output.finish().unwrap();
            peer.join().unwrap();
            assert_eq!(budget.usage().unwrap(), (0, 0));
            assert_eq!(columns[0].as_ref(), &[1; 4]);
            assert_eq!(columns[1].as_ref(), &[2; 4]);
            assert!(batch.finish().is_err());
            return;
        }
        let mut results = [None, None];
        batch
            .execute_all_with(&client, &budget, |index| {
                if index == first {
                    // Failed whole-batch publication must not consume group a.
                    assert!(batch.finish().is_err());
                    assert!(batch.finish_group(1 - first).is_err());
                }
                results[index] = batch.finish_group(index)?.1.pop();
                assert!(batch.finish_group(index).is_err());
                if index == first {
                    consumed_tx.send(()).unwrap();
                }
                Ok(())
            })
            .unwrap();
        peer.join().unwrap();
        assert_eq!(budget.usage().unwrap(), (0, 0));
        assert!(batch.finish().is_err());
        drop(batch);
        assert_eq!(results[0].as_ref().unwrap().as_ref(), &[1; 4]);
        assert_eq!(results[1].as_ref().unwrap().as_ref(), &[2; 4]);
    }

    #[test]
    fn native_window_failure_drains_other_output_writer_before_returning_credit() {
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
            Client::new("zmq".into(), endpoints, 1, Duration::from_secs(5), 2, 2, 0).unwrap(),
        );
        let choices: Vec<_> = (0..100).map(|i| format!("key-{i}")).collect();
        let placements = client.placements(&choices);
        let keys: Vec<_> = (0..2)
            .map(|i| choices[placements.iter().position(|&p| p == i).unwrap()].clone())
            .collect();
        let field = Field {
            name: "x".into(),
            kind: "tensor".into(),
            dtype: "uint8".into(),
            shapes: vec![vec![16]; 2].into(),
            sizes: vec![16; 2].into(),
        };
        let output = Arc::new(
            BatchOutput::new(keys.clone(), vec![field.clone()], vec![(0, 1), (1, 2)]).unwrap(),
        );
        let request: Request = serde_json::from_value(serde_json::json!({
            "version":protocol::VERSION,"op":"get","partition":"p","keys":[]
        }))
        .unwrap();
        let batch = ReadBatch {
            pid: std::process::id(),
            request,
            keys,
            fields: vec![field],
            order: vec![0, 1],
            weights: vec![16, 16],
            limit: 16,
            ranges: vec![(0, 1), (1, 2)],
            destination: Destination::Mapped(Arc::clone(&output)),
            lease: None,
            sources: vec![],
        };
        let budget = Budget::new(32, 2, 5.0).unwrap();
        let (started_tx, started_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let slow = sockets.pop().unwrap();
        let slow_peer = thread::spawn(move || {
            let packet = slow.recv_multipart(0).unwrap();
            let request: Request = rmp_serde::from_slice(&packet[0]).unwrap();
            started_tx.send(()).unwrap();
            release_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            let response = Response {
                keys: request.keys,
                fields: vec![Field {
                    name: "x".into(),
                    kind: "tensor".into(),
                    dtype: "uint8".into(),
                    shapes: vec![vec![16]].into(),
                    sizes: vec![16].into(),
                }],
                ..Default::default()
            };
            slow.send_multipart(protocol::reply(response, vec![vec![0x5au8; 16]]), 0)
                .unwrap();
        });
        let fast = sockets.pop().unwrap();
        let fast_peer = thread::spawn(move || {
            fast.recv_multipart(0).unwrap();
            fast.send_multipart(protocol::error::<Vec<u8>>("injected read failure"), 0)
                .unwrap();
        });
        let (done_tx, done_rx) = mpsc::channel();
        let worker_client = Arc::clone(&client);
        let worker_budget = Arc::clone(&budget);
        let worker = thread::spawn(move || {
            let result = batch.execute_all(&worker_client, &worker_budget);
            assert!(batch.finish().is_err());
            done_tx.send(result).unwrap();
        });
        started_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert!(done_rx.recv_timeout(Duration::from_millis(30)).is_err());
        assert!(budget.usage().unwrap().0 >= 16);
        assert!(output.finish().is_err());
        release_tx.send(()).unwrap();
        let error = done_rx
            .recv_timeout(Duration::from_secs(5))
            .unwrap()
            .unwrap_err();
        assert!(
            matches!(error, ReadError::Invalid(e) | ReadError::Response(e) if e.contains("injected read failure"))
        );
        worker.join().unwrap();
        fast_peer.join().unwrap();
        slow_peer.join().unwrap();
        assert_eq!(budget.usage().unwrap(), (0, 0));
        assert!(output.finish().is_err());
        client.close();
    }

    fn optimum(sizes: &[usize], groups: usize) -> usize {
        if groups == 1 {
            return sizes.iter().sum();
        }
        (1..=sizes.len() - groups + 1)
            .map(|end| {
                sizes[..end]
                    .iter()
                    .sum::<usize>()
                    .max(optimum(&sizes[end..], groups - 1))
            })
            .min()
            .unwrap()
    }

    #[test]
    fn grouped_columns_cover_each_field_and_minimize_the_heaviest_contiguous_job() {
        // Exhaustively compare against an independent partition enumerator,
        // including zeros and skew. No expectation depends on one workload.
        for length in 1u32..=6 {
            for pattern in 0..4usize.pow(length) {
                let sizes: Vec<_> = (0..length).map(|i| (pattern >> (i * 2)) & 3).collect();
                let weights: Vec<_> = sizes.iter().map(|&n| n.max(1)).collect();
                for owners in 1..=sizes.len() + 1 {
                    let groups = column_groups(&sizes, owners).unwrap();
                    let count = owners.min(sizes.len());
                    assert_eq!(groups.len(), count);
                    assert_eq!(
                        groups.iter().flat_map(|g| g.clone()).collect::<Vec<_>>(),
                        (0..sizes.len()).collect::<Vec<_>>()
                    );
                    assert!(groups.iter().all(|g| !g.is_empty()));
                    let peak = groups
                        .iter()
                        .map(|g| weights[g.clone()].iter().sum::<usize>())
                        .max()
                        .unwrap();
                    assert_eq!(peak, optimum(&weights, count), "{sizes:?}, {owners}");
                }
            }
        }
    }

    #[test]
    fn grouping_rejects_invalid_budgets_and_checks_large_byte_counts() {
        assert!(column_groups(&[], 2).is_err());
        assert!(column_groups(&[1], 0).is_err());
        assert!(column_groups(&[usize::MAX, 1], 2).is_err());
        assert_eq!(column_groups(&[usize::MAX], 2).unwrap(), vec![0..1]);
        assert_eq!(
            column_groups(&[usize::MAX - 2, 1, 1], 2).unwrap(),
            vec![0..1, 1..3]
        );
    }

    #[test]
    fn object_columns_complete_independently_without_changing_tensor_only_groups() {
        let sizes = [8, 0, 3, 2, 7, 4];
        let mut fields: Vec<_> = sizes
            .iter()
            .enumerate()
            .map(|(index, &size)| Field {
                name: index.to_string(),
                kind: "tensor".into(),
                dtype: "uint8".into(),
                shapes: vec![vec![size]].into(),
                sizes: vec![size].into(),
            })
            .collect();
        for owners in 1..=sizes.len() + 1 {
            assert_eq!(
                output_groups(&fields, &sizes, owners).unwrap(),
                column_groups(&sizes, owners).unwrap()
            );
        }
        for mask in 1..1 << fields.len() {
            for (index, field) in fields.iter_mut().enumerate() {
                field.kind = if mask & (1 << index) == 0 {
                    "tensor"
                } else {
                    "object"
                }
                .into();
            }
            for owners in 1..=sizes.len() + 1 {
                let groups = output_groups(&fields, &sizes, owners).unwrap();
                assert_eq!(
                    groups.iter().flat_map(|g| g.clone()).collect::<Vec<_>>(),
                    (0..fields.len()).collect::<Vec<_>>()
                );
                for group in groups {
                    assert!(!group.is_empty());
                    if fields[group.clone()].iter().any(|f| f.kind == "object") {
                        assert_eq!(group.len(), 1);
                    }
                }
            }
        }
    }
}
