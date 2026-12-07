// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

//! Private final columns with owned, partitionable non-overlapping write grants.
use crate::{
    Result,
    buffers::BufferPool,
    copy_executor::{CopyExecutor, CopyPlan},
    output_allocation::{Allocation, OutputColumn},
    protocol::{Field, Response},
    routing::Reply,
    trace,
};
use std::{
    cell::UnsafeCell,
    collections::BTreeSet,
    mem::MaybeUninit,
    ops::Range,
    ptr::NonNull,
    sync::{Arc, Mutex},
};

#[cfg(all(test, target_os = "linux"))]
mod assembly_probe {
    use super::*;
    include!("../scripts/diagnostics/get_assembly_probe.rs");
}

#[derive(Debug)]
pub enum ReadError {
    Invalid(String),
    Response(String),
}
impl From<String> for ReadError {
    fn from(error: String) -> Self {
        Self::Invalid(error)
    }
}

// The allocation never moves or resizes while grants exist. Only a grant can
// access its bytes; only finish, after all grants complete, can take ownership.
struct Column {
    owner: UnsafeCell<Option<Arc<Allocation>>>,
    pointer: NonNull<MaybeUninit<u8>>,
}
// SAFETY: BatchOutput issues each prevalidated, disjoint range exactly once.
// No shared byte view exists before finish. Every grant keeps BatchOutput alive
// through its chunk owner; completion waits for every child's mutable slices
// (including pool jobs) to expire.
unsafe impl Send for Column {}
unsafe impl Sync for Column {}

impl Column {
    fn new(size: usize, pool: Option<&Arc<BufferPool>>) -> Result<Self> {
        let allocation = Allocation::new(size, pool)?;
        let pointer = NonNull::new(allocation.address().cast()).unwrap();
        Ok(Self {
            owner: UnsafeCell::new(Some(allocation)),
            pointer,
        })
    }

    /// Caller must hold a live grant, which prevents finish from taking owner.
    unsafe fn retain(&self) -> Arc<Allocation> {
        // SAFETY: a live grant keeps its chunk Writing until it drops. Only
        // finish mutates owner, after every grant is gone and Complete.
        Arc::clone(unsafe { &*self.owner.get() }.as_ref().unwrap())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    Pending,
    Writing,
    Complete,
    Failed,
}
struct State {
    chunks: Vec<Phase>,
    published: bool,
}

struct OutputRange {
    rows: Range<usize>,
    positions: Vec<usize>,
}

fn output_ranges(rows: &[usize]) -> Vec<OutputRange> {
    let mut sorted: Vec<_> = rows.iter().copied().enumerate().collect();
    sorted.sort_unstable_by_key(|&(_, row)| row);
    let mut runs: Vec<OutputRange> = vec![];
    for (position, row) in sorted {
        if let Some(last) = runs.last_mut()
            && last.rows.end == row
        {
            last.rows.end += 1;
            last.positions.push(position);
        } else {
            runs.push(OutputRange {
                rows: row..row + 1,
                positions: vec![position],
            });
        }
    }
    runs
}

pub struct BatchOutput {
    pid: u32,
    keys: Vec<String>,
    fields: Vec<Field>,
    offsets: Vec<Vec<usize>>,
    ranges: Vec<Range<usize>>,
    order: Vec<usize>,
    columns: Vec<Column>,
    state: Mutex<State>,
}

impl BatchOutput {
    pub fn new(keys: Vec<String>, fields: Vec<Field>, ranges: Vec<(usize, usize)>) -> Result<Self> {
        Self::mapped(keys, fields, ranges, None)
    }

    pub fn mapped(
        keys: Vec<String>,
        fields: Vec<Field>,
        ranges: Vec<(usize, usize)>,
        order: Option<Vec<usize>>,
    ) -> Result<Self> {
        Self::allocate(keys, fields, ranges, order, None)
    }

    pub(crate) fn receive(
        keys: Vec<String>,
        fields: Vec<Field>,
        pool: Option<&Arc<BufferPool>>,
    ) -> Result<Self> {
        let count = keys.len();
        Self::allocate(keys, fields, vec![(0, count)], None, pool)
    }

    fn allocate(
        keys: Vec<String>,
        fields: Vec<Field>,
        ranges: Vec<(usize, usize)>,
        order: Option<Vec<usize>>,
        pool: Option<&Arc<BufferPool>>,
    ) -> Result<Self> {
        if keys.is_empty()
            || fields.is_empty()
            || fields.len() >= crate::protocol::MAX_FRAMES
            || ranges.is_empty()
        {
            return Err("output requires keys, fields and chunks".into());
        }
        if keys.iter().any(String::is_empty) {
            return Err("output keys must be nonempty".into());
        }
        let order = order.unwrap_or_else(|| (0..keys.len()).collect());
        crate::read_plan::validate_order(&order, keys.len())?;
        let mut next = 0;
        for &(start, stop) in &ranges {
            if start != next || start >= stop || stop > keys.len() {
                return Err("output chunks must partition the requested rows".into());
            }
            next = stop;
        }
        if next != keys.len() {
            return Err("output chunks do not cover all rows".into());
        }
        let mut names = BTreeSet::new();
        let mut offsets = vec![];
        for field in &fields {
            if field.name.is_empty() || !names.insert(&field.name) {
                return Err("output fields must have distinct nonempty names".into());
            }
            field.validate_rows(keys.len())?;
            let mut ends = vec![0usize];
            for &size in field.sizes.iter() {
                ends.push(
                    ends.last()
                        .unwrap()
                        .checked_add(size)
                        .ok_or("output size overflow")?,
                );
            }
            offsets.push(ends);
        }
        let total = offsets
            .iter()
            .try_fold(0usize, |sum, o| sum.checked_add(*o.last().unwrap()))
            .ok_or("output size overflow")?;
        let allocation = trace::Span::new("output.allocate", total as u64);
        let columns = offsets
            .iter()
            .map(|o| Column::new(*o.last().unwrap(), pool))
            .collect::<Result<_>>();
        allocation.finish(i32::from(columns.is_err()));
        let columns = columns?;
        let count = ranges.len();
        Ok(Self {
            pid: std::process::id(),
            keys,
            fields,
            offsets,
            ranges: ranges.into_iter().map(|(a, b)| a..b).collect(),
            order,
            columns,
            state: Mutex::new(State {
                chunks: vec![Phase::Pending; count],
                published: false,
            }),
        })
    }

    fn check_process(&self) -> Result<()> {
        if self.pid != std::process::id() {
            return Err("output cannot be used after fork".into());
        }
        Ok(())
    }

    pub fn begin(self: &Arc<Self>, index: usize, keys: &[String]) -> Result<WriteGrant> {
        self.check_process()?;
        let range = self.ranges.get(index).ok_or("invalid output chunk")?;
        if keys.len() != range.len()
            || keys
                .iter()
                .zip(&self.order[range.clone()])
                .any(|(key, &row)| key != &self.keys[row])
        {
            return Err("unexpected keys for output chunk".into());
        }
        let rows = self.order[range.clone()].to_vec();
        let destinations = output_ranges(&rows);
        let columns = (0..self.fields.len()).collect();
        let mut state = self.state.lock().map_err(|_| "output state poisoned")?;
        if state.published || state.chunks.contains(&Phase::Failed) {
            return Err("output is failed or already published".into());
        }
        if state.chunks[index] != Phase::Pending {
            return Err("output chunk already claimed".into());
        }
        state.chunks[index] = Phase::Writing;
        Ok(WriteGrant {
            chunk: Arc::new(ChunkCompletion {
                output: Arc::clone(self),
                indexes: index..index + 1,
            }),
            rows,
            columns,
            destinations,
            completed: false,
        })
    }

    /// Claim a complete merged result in final row order. All original chunks
    /// remain unpublished until every child has drained, including on failure.
    pub(crate) fn begin_merged(
        self: &Arc<Self>,
        keys: &[&[String]],
    ) -> Result<(WriteGrant, Vec<Vec<usize>>)> {
        self.check_process()?;
        if keys.len() != self.ranges.len()
            || keys.iter().zip(&self.ranges).any(|(keys, range)| {
                keys.len() != range.len()
                    || keys
                        .iter()
                        .zip(&self.order[range.clone()])
                        .any(|(key, &row)| key != &self.keys[row])
            })
        {
            return Err("unexpected keys for merged output".into());
        }
        let positions = self
            .ranges
            .iter()
            .map(|r| self.order[r.clone()].to_vec())
            .collect();
        let rows: Vec<_> = (0..self.keys.len()).collect();
        let destinations = output_ranges(&rows);
        let columns = (0..self.fields.len()).collect();
        let mut state = self.state.lock().map_err(|_| "output state poisoned")?;
        if state.published || state.chunks.iter().any(|p| *p != Phase::Pending) {
            return Err("output has already started".into());
        }
        state.chunks.fill(Phase::Writing);
        Ok((
            WriteGrant {
                chunk: Arc::new(ChunkCompletion {
                    output: Arc::clone(self),
                    indexes: 0..state.chunks.len(),
                }),
                rows,
                columns,
                destinations,
                completed: false,
            },
            positions,
        ))
    }

    pub fn check_finished(&self) -> Result<()> {
        self.check_process()?;
        let state = self.state.lock().map_err(|_| "output state poisoned")?;
        if state.published || state.chunks.iter().any(|p| *p != Phase::Complete) {
            return Err("output is incomplete, failed or already published".into());
        }
        Ok(())
    }

    pub fn check_pending(&self) -> Result<()> {
        self.check_process()?;
        let state = self.state.lock().map_err(|_| "output state poisoned")?;
        if state.published || state.chunks.iter().any(|p| *p != Phase::Pending) {
            return Err("output has already started".into());
        }
        Ok(())
    }

    pub fn finish(&self) -> Result<Vec<OutputColumn>> {
        self.check_process()?;
        let mut state = self.state.lock().map_err(|_| "output state poisoned")?;
        if state.published || state.chunks.iter().any(|p| *p != Phase::Complete) {
            return Err("output is incomplete, failed or already published".into());
        }
        state.published = true;
        // SAFETY: every grant has completed after dropping all mutable slices;
        // published prevents future grants and repeat ownership transfer.
        Ok(self
            .columns
            .iter()
            .map(|c| unsafe { OutputColumn::initialized((&mut *c.owner.get()).take().unwrap()) })
            .collect())
    }

    #[cfg(test)]
    pub(crate) fn weak_allocations(&self) -> Vec<std::sync::Weak<Allocation>> {
        let _state = self.state.lock().unwrap();
        self.columns
            .iter()
            // SAFETY: the state lock excludes publication taking these owners.
            .map(|column| {
                unsafe { &*column.owner.get() }
                    .as_ref()
                    .map(Arc::downgrade)
                    .unwrap()
            })
            .collect()
    }

    #[cfg(all(test, feature = "ucx"))]
    pub(crate) fn has_exclusive_allocations(&self) -> bool {
        let _state = self.state.lock().unwrap();
        self.columns.iter().all(|column| {
            // SAFETY: the state lock excludes finish taking these owner slots.
            unsafe { &*column.owner.get() }
                .as_ref()
                .is_some_and(|allocation| Arc::strong_count(allocation) == 1)
        })
    }
}

struct ChunkCompletion {
    output: Arc<BatchOutput>,
    indexes: Range<usize>,
}

// The last grant decides completion. Any failed grant marks the chunk Failed
// before releasing this owner; success cannot revive it. Only fully constructed
// grants own this object, so no fallible preparation may follow its creation.
impl Drop for ChunkCompletion {
    fn drop(&mut self) {
        if self.output.pid != std::process::id() {
            return;
        }
        if let Ok(mut state) = self.output.state.lock() {
            for index in self.indexes.clone() {
                if state.chunks[index] == Phase::Writing {
                    state.chunks[index] = Phase::Complete;
                }
            }
        }
    }
}

/// Unique authority for some output rows and columns. It can move into a worker
/// queue or split into disjoint children, but cannot be cloned.
pub struct WriteGrant {
    chunk: Arc<ChunkCompletion>,
    // Global output row for each request position in this grant.
    rows: Vec<usize>,
    // Global output column for each local field position in this grant.
    columns: Vec<usize>,
    destinations: Vec<OutputRange>,
    completed: bool,
}

/// Retains a column for registration only. It grants no read/write authority;
/// uninitialized bytes may only be filled through a validated WriteGrant.
#[cfg(feature = "ucx")]
pub(crate) struct OutputAllocation {
    allocation: Arc<Allocation>,
}
#[cfg(feature = "ucx")]
impl OutputAllocation {
    pub(crate) fn scratch(length: usize, pool: Option<&Arc<BufferPool>>) -> Result<Self> {
        Ok(Self {
            allocation: Allocation::new(length, pool)?,
        })
    }

    #[cfg(test)]
    pub(crate) fn is_exclusive(&self) -> bool {
        Arc::strong_count(&self.allocation) == 1
    }

    pub fn same_allocation(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.allocation, &other.allocation)
    }
    pub fn address(&self) -> *mut std::ffi::c_void {
        self.allocation.address().cast()
    }
    pub fn len(&self) -> usize {
        self.allocation.len()
    }
    pub fn covers(&self, granted: &RegisteredOutput) -> bool {
        Arc::ptr_eq(&self.allocation, &granted.allocation)
    }
}

/// Keeps the complete allocation alive, while `ranges` grants writes only to
/// selected rows after response validation. No mutable whole-column slice exists.
#[cfg(feature = "ucx")]
pub(crate) struct RegisteredOutput {
    allocation: Arc<Allocation>,
    pub ranges: Vec<Range<usize>>,
}

/// Validated exclusive destinations, still unpublished. A multi-peer owner can
/// prepare every response before starting DMA, then complete all grants only
/// after the whole operation has drained and released its registrations.
#[cfg(feature = "ucx")]
pub(crate) struct RegisteredWrite {
    outputs: Vec<RegisteredOutput>,
    grant: WriteGrant,
}
#[cfg(feature = "ucx")]
impl RegisteredWrite {
    pub fn outputs(&self) -> &[RegisteredOutput] {
        &self.outputs
    }

    /// # Safety
    /// Every granted byte is initialized, all writes have completed/drained,
    /// and no registration, pointer or outstanding write authority may escape.
    pub unsafe fn complete(mut self) {
        // Drop the borrowed-output owners before the grant can publish its chunk.
        drop(self.outputs);
        self.grant.completed = true;
    }
}
#[cfg(feature = "ucx")]
impl RegisteredOutput {
    pub fn address(&self) -> *mut std::ffi::c_void {
        self.allocation.address().cast()
    }
}

impl WriteGrant {
    pub(crate) fn reclaim_with(&self, copies: &Arc<CopyExecutor>) {
        for &column in &self.columns {
            // SAFETY: this live grant excludes publication and retains each
            // column. Reclamation runs only after the last owner disappears.
            unsafe { self.chunk.output.columns[column].retain() }.reclaim_with(copies);
        }
    }

    /// Partition request positions by actual bytes in this grant's columns.
    /// An oversized row stays whole; the transport retains its uncached path.
    pub(crate) fn row_windows(
        &self,
        positions: &[usize],
        limit: usize,
    ) -> Result<Vec<Range<usize>>> {
        if positions.is_empty() || limit == 0 {
            return Err("read windows require rows and a byte limit".into());
        }
        let out = &self.chunk.output;
        let mut windows = vec![];
        let mut start = 0;
        let mut used = 0usize;
        for (index, &position) in positions.iter().enumerate() {
            let row = *self
                .rows
                .get(position)
                .ok_or("read position outside grant")?;
            let bytes = self
                .columns
                .iter()
                .try_fold(0usize, |n, &column| {
                    n.checked_add(out.offsets[column][row + 1] - out.offsets[column][row])
                })
                .ok_or("read window size overflow")?;
            if index > start && bytes > limit.saturating_sub(used) {
                windows.push(start..index);
                start = index;
                used = 0;
            }
            used = used.checked_add(bytes).ok_or("read window size overflow")?;
        }
        windows.push(start..positions.len());
        Ok(windows)
    }

    /// Retain known final columns before the response arrives. Registration may
    /// overlap source preparation; no DMA is permitted until prepare_registered
    /// validates that response and supplies its exclusive destination ranges.
    #[cfg(feature = "ucx")]
    pub(crate) fn registration_allocations(&self) -> Result<Vec<OutputAllocation>> {
        self.chunk.output.check_process()?;
        Ok(self
            .columns
            .iter()
            .map(|&column| OutputAllocation {
                // SAFETY: this live grant excludes batch publication.
                allocation: unsafe { self.chunk.output.columns[column].retain() },
            })
            .collect())
    }

    /// Disjoint grants prove whole-column ownership. Contiguity is measured in
    /// bytes, so empty rows neither create gaps nor require page-fill calls.
    #[cfg(feature = "ucx")]
    pub(crate) fn column_coverage(&self, allocation: &OutputAllocation) -> (usize, bool) {
        let out = &self.chunk.output;
        let Some(&column) = self.columns.iter().find(|&&column| {
            out.columns[column].pointer.as_ptr().cast::<u8>() == allocation.allocation.address()
        }) else {
            return (0, true);
        };
        let mut bytes = 0;
        let mut previous_end = None;
        let mut contiguous = true;
        for &row in &self.rows {
            let start = out.offsets[column][row];
            let end = out.offsets[column][row + 1];
            if start == end {
                continue;
            }
            contiguous &= previous_end.is_none_or(|previous| previous == start);
            bytes += end - start;
            previous_end = Some(end);
        }
        (bytes, contiguous)
    }

    /// Consume the parent authority and partition it by local request position.
    /// Repeated keys remain different rows. No empty, missing or duplicate
    /// position is permitted, including across recursively split children.
    pub fn split(self, groups: &[Vec<usize>]) -> Result<Vec<Self>> {
        let fields = (0..self.columns.len()).collect();
        self.split_by(groups, &[fields])
    }

    /// Partition the row-by-column authority, using positions within this
    /// parent. Each axis must be a complete permutation split into nonempty
    /// groups. Children are returned row-group first, then column-group.
    pub fn split_by(
        mut self,
        row_groups: &[Vec<usize>],
        column_groups: &[Vec<usize>],
    ) -> Result<Vec<Self>> {
        self.chunk.output.check_process()?;
        for (groups, length) in [
            (row_groups, self.rows.len()),
            (column_groups, self.columns.len()),
        ] {
            if groups.is_empty() || groups.iter().any(Vec::is_empty) {
                return Err("output split requires nonempty groups".into());
            }
            crate::read_plan::validate_order(
                &groups.iter().flatten().copied().collect::<Vec<_>>(),
                length,
            )?;
        }
        let mut children = Vec::new();
        for positions in row_groups {
            for fields in column_groups {
                let rows: Vec<_> = positions.iter().map(|&row| self.rows[row]).collect();
                let columns = fields.iter().map(|&column| self.columns[column]).collect();
                let destinations = output_ranges(&rows);
                children.push(Self {
                    chunk: Arc::clone(&self.chunk),
                    rows,
                    columns,
                    destinations,
                    completed: false,
                });
            }
        }
        // The children cover exactly this parent's byte authority. The last
        // child can complete the chunk only if none of its siblings failed.
        self.completed = true;
        Ok(children)
    }

    /// Validate payload metadata independently of where its bytes are received.
    /// Return output column indices in response order. No output is exposed.
    fn validate_response(
        &self,
        positions: &[usize],
        response: &Response,
        lengths: &[usize],
    ) -> std::result::Result<Vec<usize>, ReadError> {
        let out = &self.chunk.output;
        if let Some(error) = &response.error {
            return Err(ReadError::Response(error.clone()));
        }
        if positions.len() != response.keys.len()
            || response.fields.len() != self.columns.len()
            || lengths.len() != self.columns.len()
        {
            return Err("payload layout changed during batch GET".to_string().into());
        }
        for (&row, key) in positions.iter().zip(&response.keys) {
            if row >= self.rows.len() || key != &out.keys[self.rows[row]] {
                return Err("storage returned unexpected rows or keys"
                    .to_string()
                    .into());
            }
        }
        let mut columns = Vec::with_capacity(response.fields.len());
        for (field, &length) in response.fields.iter().zip(lengths) {
            let column = out
                .fields
                .iter()
                .position(|f| f.name == field.name)
                .ok_or_else(|| "payload layout changed during batch GET".to_string())?;
            let expected = &out.fields[column];
            if !self.columns.contains(&column) {
                return Err("response field is outside output grant".to_string().into());
            }
            if columns.contains(&column) {
                return Err("duplicate response fields".to_string().into());
            }
            if field.kind != expected.kind
                || field.dtype != expected.dtype
                || field.sizes.len() != positions.len()
                || field.shapes.len() != positions.len()
            {
                return Err("payload layout changed during batch GET".to_string().into());
            }
            let mut total = 0usize;
            for (local, &row) in positions.iter().enumerate() {
                let global = self.rows[row];
                if field.sizes[local] != expected.sizes[global]
                    || field.shapes[local] != expected.shapes[global]
                {
                    return Err("payload layout changed during batch GET".to_string().into());
                }
                total = total
                    .checked_add(field.sizes[local])
                    .ok_or_else(|| "payload size overflow".to_string())?;
            }
            if total != length {
                return Err("invalid storage payload length".to_string().into());
            }
            columns.push(column);
        }
        Ok(columns)
    }

    fn plans<'a, B: AsRef<[u8]>>(
        &self,
        replies: &'a [Reply<B>],
    ) -> std::result::Result<Vec<CopyPlan<'a>>, ReadError> {
        let rows = &self.rows;
        let mut seen = vec![false; rows.len()];
        let mut mappings = Vec::with_capacity(replies.len());
        for (positions, response, blobs) in replies {
            mappings.push(self.validate_response(
                positions,
                response,
                &blobs.iter().map(|b| b.as_ref().len()).collect::<Vec<_>>(),
            )?);
            for &row in positions {
                if std::mem::replace(&mut seen[row], true) {
                    return Err("storage returned unexpected rows or keys"
                        .to_string()
                        .into());
                }
            }
        }
        if seen.iter().any(|seen| !seen) {
            return Err("storage omitted output rows".to_string().into());
        }
        let mut plans = vec![];
        for &column in &self.columns {
            let mut pieces = vec![&[][..]; rows.len()];
            for ((positions, response, blobs), columns) in replies.iter().zip(&mappings) {
                let index = columns.iter().position(|&c| c == column).unwrap();
                let mut offset = 0;
                for (local, &row) in positions.iter().enumerate() {
                    let end = offset + response.fields[index].sizes[local];
                    pieces[row] = &blobs[index].as_ref()[offset..end];
                    offset = end;
                }
            }
            for run in &self.destinations {
                plans.push(CopyPlan::new(
                    run.positions.iter().map(|&row| pieces[row]).collect(),
                )?);
            }
        }
        Ok(plans)
    }

    #[cfg(any(feature = "ucx", test))]
    fn stream_columns(
        &self,
        response: &mut Response,
        lengths: &[usize],
    ) -> std::result::Result<Vec<usize>, ReadError> {
        self.chunk.output.check_process()?;
        let validate = trace::Span::new("output.validate", 0);
        response.expand(self.rows.len())?;
        let positions: Vec<_> = (0..self.rows.len()).collect();
        let columns = self.validate_response(&positions, response, lengths)?;
        validate.finish(0);
        Ok(columns)
    }

    /// # Safety
    /// The consumer may register full allocations, but writes only `ranges`.
    /// Success initializes every granted byte. All DMA is completed/drained and
    /// registrations released before returning; unmap failures retain owners and
    /// return an error. No native pointer or write authority may escape success.
    #[cfg(all(feature = "ucx", test))]
    pub(crate) unsafe fn write_registered(
        self,
        header: &[u8],
        lengths: &[usize],
        consume: impl FnOnce(&[RegisteredOutput]) -> Result<()>,
    ) -> std::result::Result<(), ReadError> {
        let mut response = rmp_serde::from_slice(header).map_err(|e| e.to_string())?;
        let prepared = self.prepare_registered(&mut response, lengths)?;
        consume(prepared.outputs())?;
        // SAFETY: the caller's callback contract guarantees completion and
        // registration release before a successful return.
        unsafe { prepared.complete() };
        Ok(())
    }

    /// Validate without transferring bytes or completing the grant. Dropping a
    /// prepared write remains a failed grant, including after sibling success.
    #[cfg(feature = "ucx")]
    pub(crate) fn prepare_registered(
        self,
        response: &mut Response,
        lengths: &[usize],
    ) -> std::result::Result<RegisteredWrite, ReadError> {
        let columns = self.stream_columns(response, lengths)?;
        let destinations = columns
            .into_iter()
            .map(|column| RegisteredOutput {
                // SAFETY: self remains the live write grant in RegisteredWrite.
                allocation: unsafe { self.chunk.output.columns[column].retain() },
                ranges: self
                    .rows
                    .iter()
                    .map(|&row| {
                        let offsets = &self.chunk.output.offsets[column];
                        offsets[row]..offsets[row + 1]
                    })
                    .collect(),
            })
            .collect();
        Ok(RegisteredWrite {
            outputs: destinations,
            grant: self,
        })
    }

    /// Validate the complete response before receiving any payload into private
    /// output. The consumer gets exclusive slices in wire field/row order and
    /// must initialize all of them before success.
    ///
    /// # Safety
    /// Success must prove every supplied byte initialized. A scope must drain all CPU
    /// work before the consumer returns; the grant remains the sole authority.
    #[cfg(any(feature = "ucx", test))]
    pub(crate) unsafe fn write_stream(
        mut self,
        header: &[u8],
        lengths: &[usize],
        consume: impl FnOnce(Vec<&mut [MaybeUninit<u8>]>) -> Result<()>,
    ) -> std::result::Result<(), ReadError> {
        let mut response = rmp_serde::from_slice(header).map_err(|e| e.to_string())?;
        let columns = self.stream_columns(&mut response, lengths)?;
        let mut slices = Vec::new();
        for column in columns {
            for &row in &self.rows {
                let offsets = &self.chunk.output.offsets[column];
                let range = offsets[row]..offsets[row + 1];
                // SAFETY: validated fields are a permutation; grant rows are
                // unique and disjoint from other grants. Allocation stays alive
                // and cannot resize/publish while this exclusive borrow lives.
                slices.push(unsafe {
                    std::slice::from_raw_parts_mut(
                        self.chunk.output.columns[column]
                            .pointer
                            .as_ptr()
                            .add(range.start),
                        range.len(),
                    )
                });
            }
        }
        let copy = trace::Span::new("output.stream", lengths.iter().sum::<usize>() as u64);
        let result = consume(slices);
        copy.finish(i32::from(result.is_err()));
        result?;
        self.completed = true;
        Ok(())
    }

    // Safe callers cannot retain these slices across commit or make a second
    // simultaneous call: the output slices borrow this grant exclusively.
    fn destinations(&mut self) -> Vec<&mut [MaybeUninit<u8>]> {
        self.columns
            .iter()
            .map(|&column| {
                (
                    &self.chunk.output.columns[column],
                    &self.chunk.output.offsets[column],
                )
            })
            .flat_map(|(column, offsets)| {
                self.destinations.iter().map(move |run| {
                    let range = offsets[run.rows.start]..offsets[run.rows.end];
                    // SAFETY: construction validates a full row permutation and
                    // partition, with disjoint coalesced ranges and checked offsets.
                    // begin uniquely claims this chunk. Other grants have disjoint
                    // ranges. No Vec access, resize, publication or deallocation occurs
                    // while any grant is live. Empty slices also use a nonnull pointer.
                    unsafe {
                        std::slice::from_raw_parts_mut(
                            column.pointer.as_ptr().add(range.start),
                            range.len(),
                        )
                    }
                })
            })
            .collect()
    }

    pub fn write<B: AsRef<[u8]>>(
        mut self,
        replies: &[Reply<B>],
        executor: &CopyExecutor,
    ) -> std::result::Result<(), ReadError> {
        self.chunk.output.check_process()?;
        let validate = trace::Span::new("output.validate", 0);
        let plans = self.plans(replies);
        validate.finish(i32::from(plans.is_err()));
        let plans = plans?;
        let bytes: usize = plans.iter().map(CopyPlan::len).sum();
        let copy = trace::Span::new("output.copy", bytes as u64);
        let result = executor.copy(self.destinations(), &plans, "output.copy_worker");
        copy.finish(i32::from(result.is_err()));
        result?;
        self.completed = true;
        Ok(())
    }

    pub fn write_packet(
        self,
        mut packet: Vec<crate::buffers::Frame>,
        executor: &CopyExecutor,
    ) -> std::result::Result<(), ReadError> {
        self.chunk.output.check_process()?;
        crate::protocol::validate_packet(&packet)?;
        let mut response: crate::protocol::Response =
            rmp_serde::from_slice(&packet.remove(0)).map_err(|e| e.to_string())?;
        response.expand(self.rows.len())?;
        let positions = (0..self.rows.len()).collect();
        self.write(&[(positions, response, packet)], executor)
    }
}

impl Drop for WriteGrant {
    fn drop(&mut self) {
        // A queued grant may be inherited across fork. Never touch a mutex
        // whose owning parent thread does not exist in the child.
        if self.completed || self.chunk.output.pid != std::process::id() {
            return;
        }
        if let Ok(mut state) = self.chunk.output.state.lock() {
            state.chunks[self.chunk.indexes.clone()].fill(Phase::Failed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::Response;
    use std::sync::Arc;

    #[test]
    fn merged_output_claims_all_chunks_and_cannot_publish_after_child_failure() {
        for fail in [false, true] {
            let keys = vec!["a".into(), "b".into()];
            let fields = vec![field("x", &[1, 1]), field("y", &[1, 1])];
            let output = Arc::new(
                BatchOutput::mapped(
                    keys.clone(),
                    fields.clone(),
                    vec![(0, 1), (1, 2)],
                    Some(vec![1, 0]),
                )
                .unwrap(),
            );
            assert!(
                output
                    .begin_merged(&[&["a".into()], &["b".into()]])
                    .is_err()
            );
            let (grant, positions) = output
                .begin_merged(&[&["b".into()], &["a".into()]])
                .unwrap();
            assert_eq!(positions, vec![vec![1], vec![0]]);
            assert!(output.begin(0, &["b".into()]).is_err());
            let copies = CopyExecutor::new(2).unwrap();
            let mut grants = grant
                .split_by(&[vec![0, 1]], &[vec![0], vec![1]])
                .unwrap()
                .into_iter();
            for (index, grant) in grants.by_ref().enumerate() {
                if index == 1 && fail {
                    drop(grant);
                    break;
                }
                let response = Response {
                    keys: keys.clone(),
                    fields: vec![fields[index].clone()],
                    ..Default::default()
                };
                grant
                    .write_packet(
                        crate::protocol::reply(
                            response,
                            vec![crate::buffers::Frame::Owned(vec![3, 7])],
                        ),
                        &copies,
                    )
                    .unwrap();
                if index == 0 {
                    assert!(output.finish().is_err());
                }
            }
            drop(grants);
            if fail {
                assert!(output.finish().is_err());
            } else {
                assert!(
                    output
                        .finish()
                        .unwrap()
                        .iter()
                        .all(|column| column[..] == [3, 7])
                );
            }
        }
    }

    fn field(name: &str, sizes: &[usize]) -> Field {
        Field {
            name: name.into(),
            kind: "tensor".into(),
            dtype: "uint8".into(),
            shapes: sizes.iter().map(|&n| vec![n]).collect(),
            sizes: sizes.into(),
        }
    }
    fn keys(n: usize) -> Vec<String> {
        (0..n).map(|i| format!("key-{i}")).collect()
    }

    #[test]
    fn row_windows_follow_selected_column_bytes_and_permuted_grants() {
        let out = Arc::new(
            BatchOutput::new(
                keys(5),
                vec![field("a", &[0, 3, 4, 13, 2]), field("b", &[1; 5])],
                vec![(0, 5)],
            )
            .unwrap(),
        );
        let grant = out.begin(0, &keys(5)).unwrap();
        let mut grants = grant
            .split_by(&[vec![3, 0, 4, 2, 1]], &[vec![1], vec![0]])
            .unwrap();
        let large = grants.pop().unwrap();
        assert_eq!(
            large.row_windows(&[0, 1, 2, 3, 4], 5).unwrap(),
            vec![0..2, 2..3, 3..4, 4..5]
        );
        assert_eq!(
            large.row_windows(&[4, 2, 1, 3, 0], 5).unwrap(),
            vec![0..3, 3..4, 4..5]
        );
        assert_eq!(
            grants[0].row_windows(&[0, 1, 2, 3, 4], 3).unwrap(),
            vec![0..3, 3..5]
        );
        assert!(large.row_windows(&[5], 5).is_err());
        assert!(large.row_windows(&[0], 0).is_err());
    }
    fn reply(out: &BatchOutput, chunk: usize, positions: Vec<usize>) -> Reply {
        let range = out.ranges[chunk].clone();
        let mut payload = vec![];
        let fields = out
            .fields
            .iter()
            .enumerate()
            .map(|(column, f)| {
                let sizes: Vec<_> = positions
                    .iter()
                    .map(|&r| f.sizes[out.order[range.start + r]])
                    .collect();
                let blob = positions
                    .iter()
                    .flat_map(|&r| {
                        vec![
                            (column * 41 + out.order[range.start + r]) as u8;
                            f.sizes[out.order[range.start + r]]
                        ]
                    })
                    .collect();
                payload.push(crate::buffers::Frame::Owned(blob));
                field(&f.name, &sizes)
            })
            .collect();
        let response = Response {
            keys: positions
                .iter()
                .map(|&r| out.keys[out.order[range.start + r]].clone())
                .collect(),
            fields,
            ..Response::default()
        };
        (positions, response, payload)
    }

    fn reply_packet(out: &BatchOutput, positions: Vec<usize>) -> Vec<crate::buffers::Frame> {
        let (_, mut response, payload) = reply(out, 0, positions);
        response.compact();
        crate::protocol::reply(response, payload)
    }

    #[test]
    fn retained_receive_results_stay_independent_of_reuse_and_cache_close() {
        let pool = Arc::new(BufferPool::new("test.pool", 8));
        let copies = CopyExecutor::new(1).unwrap();
        let receive = || {
            Arc::new(BatchOutput::receive(keys(2), vec![field("a", &[4; 2])], Some(&pool)).unwrap())
        };
        let first = receive();
        first
            .begin(0, &first.keys)
            .unwrap()
            .write(&[reply(&first, 0, vec![0, 1])], &copies)
            .unwrap();
        let retained = first.finish().unwrap();
        let address = retained[0].as_ptr();
        let second = receive();
        let (rows, response, _) = reply(&second, 0, vec![0, 1]);
        second
            .begin(0, &second.keys)
            .unwrap()
            .write(&[(rows, response, vec![vec![9; 8]])], &copies)
            .unwrap();
        let newer = second.finish().unwrap();
        assert_ne!(newer[0].as_ptr(), address);
        assert_eq!(retained[0].as_ref(), &[0, 0, 0, 0, 1, 1, 1, 1]);
        drop(retained);
        let reused = receive();
        assert_eq!(
            reused.columns[0].pointer.as_ptr().cast::<u8>(),
            address.cast_mut()
        );
        assert!(reused.finish().is_err());
        pool.close();
        drop(reused);
        drop(pool);
        assert_eq!(newer[0].as_ref(), &[9; 8]);
    }

    #[cfg(feature = "ucx")]
    #[test]
    fn retained_registration_keeps_only_its_column_after_failed_batch_is_dropped() {
        let out = Arc::new(
            BatchOutput::new(
                keys(2),
                vec![
                    field("a", &[3, 7]),
                    field("b", &[4, 5]),
                    field("empty", &[0, 0]),
                ],
                vec![(0, 2)],
            )
            .unwrap(),
        );
        let batch = Arc::downgrade(&out);
        let grant = out.begin(0, &out.keys).unwrap();
        let mut allocations = grant.registration_allocations().unwrap();
        let columns: Vec<_> = allocations
            .iter()
            .map(|a| Arc::downgrade(&a.allocation))
            .collect();
        let retained = allocations.remove(0);
        drop(allocations);
        assert!(!out.has_exclusive_allocations());
        drop(grant);
        assert!(out.finish().is_err());
        drop(out);
        assert!(batch.upgrade().is_none());
        assert!(columns[0].upgrade().is_some());
        assert!(columns[1..].iter().all(|c| c.upgrade().is_none()));
        std::thread::spawn(move || drop(retained)).join().unwrap();
        assert!(columns[0].upgrade().is_none());
    }

    #[cfg(feature = "ucx")]
    #[test]
    fn grant_coverage_distinguishes_partial_and_complete_ragged_columns() {
        let out = Arc::new(
            BatchOutput::new(
                keys(5),
                vec![
                    field("a", &[0, 9, 70_000, 5, 4_097]),
                    field("b", &[1, 0, 3, 0, 2]),
                ],
                vec![(0, 5)],
            )
            .unwrap(),
        );
        let parent = out.begin(0, &out.keys).unwrap();
        let allocations = parent.registration_allocations().unwrap();
        let children = parent
            .split_by(&[vec![4, 0, 3], vec![2, 1]], &[vec![1], vec![0]])
            .unwrap();
        for allocation in &allocations {
            assert_eq!(
                children
                    .iter()
                    .map(|g| g.column_coverage(allocation).0)
                    .sum::<usize>(),
                allocation.len()
            );
            assert!(
                children
                    .iter()
                    .all(|g| g.column_coverage(allocation).0 < allocation.len())
            );
        }
        assert_eq!(children[0].column_coverage(&allocations[0]), (0, true));
        assert_eq!(children[0].column_coverage(&allocations[1]), (3, false));
        assert_eq!(children[1].column_coverage(&allocations[0]), (4_102, false));
        assert_eq!(children[2].column_coverage(&allocations[1]), (3, true));
        drop(children);
        assert!(out.finish().is_err());
    }

    #[cfg(feature = "ucx")]
    #[test]
    fn grant_contiguity_ignores_empty_rows_but_rejects_gaps_and_reordering() {
        for (rows, contiguous) in [
            (vec![0, 1, 2, 3, 4], true),
            (vec![3, 1, 0, 2, 4], true),
            (vec![2, 1, 0, 3, 4], false),
        ] {
            let out = Arc::new(
                BatchOutput::new(keys(5), vec![field("a", &[4, 0, 7, 0, 9])], vec![(0, 5)])
                    .unwrap(),
            );
            let grant = out.begin(0, &out.keys).unwrap();
            let allocation = grant.registration_allocations().unwrap().remove(0);
            let child = grant.split(&[rows]).unwrap().remove(0);
            assert_eq!(child.column_coverage(&allocation), (20, contiguous));
        }
        let out = Arc::new(
            BatchOutput::new(keys(3), vec![field("a", &[4, 7, 9])], vec![(0, 3)]).unwrap(),
        );
        let grant = out.begin(0, &out.keys).unwrap();
        let allocation = grant.registration_allocations().unwrap().remove(0);
        let children = grant.split(&[vec![0, 2], vec![1]]).unwrap();
        assert_eq!(children[0].column_coverage(&allocation), (13, false));
        assert_eq!(children[1].column_coverage(&allocation), (7, true));
    }

    #[cfg(feature = "ucx")]
    #[test]
    fn initialized_publication_preserves_allocation_identity_without_retaining_batch() {
        let out = Arc::new(
            BatchOutput::new(
                keys(2),
                vec![field("a", &[3, 7]), field("b", &[4, 5])],
                vec![(0, 2)],
            )
            .unwrap(),
        );
        let batch = Arc::downgrade(&out);
        let grant = out.begin(0, &out.keys).unwrap();
        let allocations = grant.registration_allocations().unwrap();
        let addresses: Vec<_> = allocations.iter().map(OutputAllocation::address).collect();
        let columns: Vec<_> = allocations
            .iter()
            .map(|a| Arc::downgrade(&a.allocation))
            .collect();
        // These are lifetime handles, not active MRs or DMA authorities.
        grant
            .write(
                &[reply(&out, 0, vec![0, 1])],
                &CopyExecutor::new(2).unwrap(),
            )
            .unwrap();
        let published = out.finish().unwrap();
        for (column, address) in published.iter().zip(addresses) {
            assert_eq!(
                column.as_ptr().cast_mut().cast::<std::ffi::c_void>(),
                address
            );
        }
        assert_eq!(published[0], vec![0, 0, 0, 1, 1, 1, 1, 1, 1, 1]);
        drop(out);
        assert!(batch.upgrade().is_none());
        drop(published);
        assert!(columns.iter().all(|c| c.upgrade().is_some()));
        drop(allocations);
        assert!(columns.iter().all(|c| c.upgrade().is_none()));
    }

    #[cfg(feature = "ucx")]
    #[test]
    fn finished_batch_does_not_retain_released_columns() {
        let out =
            Arc::new(BatchOutput::new(keys(2), vec![field("x", &[3, 7])], vec![(0, 2)]).unwrap());
        let grant = out.begin(0, &out.keys).unwrap();
        let allocations = grant.registration_allocations().unwrap();
        let allocation = Arc::downgrade(&allocations[0].allocation);
        drop(allocations);
        assert!(out.has_exclusive_allocations());
        grant
            .write(
                &[reply(&out, 0, vec![0, 1])],
                &CopyExecutor::new(2).unwrap(),
            )
            .unwrap();
        drop(out.finish().unwrap());
        assert!(allocation.upgrade().is_none());
        assert!(out.finish().is_err());
        assert!(out.begin(0, &out.keys).is_err());
    }

    #[cfg(feature = "ucx")]
    #[test]
    fn prepared_registrations_match_permuted_fields_and_ragged_repeated_rows() {
        let mut requested = keys(6);
        requested[4] = requested[1].clone();
        let out = Arc::new(
            BatchOutput::mapped(
                requested,
                vec![
                    field("dense", &[7; 6]),
                    field("ragged", &[0, 1, 3, 0, 2, 9]),
                    field("empty", &[0; 6]),
                    field("also_empty", &[0; 6]),
                ],
                vec![(0, 6)],
                Some(vec![3, 0, 5, 2, 1, 4]),
            )
            .unwrap(),
        );
        let request: Vec<_> = out.order.iter().map(|&row| out.keys[row].clone()).collect();
        let grants = out
            .begin(0, &request)
            .unwrap()
            .split(&[vec![0, 3, 5], vec![1, 2, 4]])
            .unwrap();
        for (grant, positions) in grants.into_iter().zip([vec![0, 3, 5], vec![1, 2, 4]]) {
            let allocations = grant.registration_allocations().unwrap();
            assert_eq!(
                allocations
                    .iter()
                    .map(OutputAllocation::len)
                    .collect::<Vec<_>>(),
                vec![42, 15, 0, 0]
            );
            assert!(out.finish().is_err());
            let (_, mut response, mut payload) = reply(&out, 0, positions);
            response.fields.reverse();
            payload.reverse();
            response.compact();
            let header = rmp_serde::to_vec_named(&response).unwrap();
            let sizes = payload.iter().map(|p| p.len()).collect::<Vec<_>>();
            // SAFETY: validated disjoint ranges are initialized exactly once;
            // no pointer or outstanding operation survives this callback.
            unsafe {
                grant.write_registered(&header, &sizes, |outputs| {
                    for (output, bytes) in outputs.iter().zip(&payload) {
                        let matching: Vec<_> =
                            allocations.iter().filter(|a| a.covers(output)).collect();
                        assert_eq!(matching.len(), 1); // Also for two zero-length columns.
                        assert_eq!(matching[0].address(), output.address());
                        let mut offset = 0;
                        for range in &output.ranges {
                            std::ptr::copy_nonoverlapping(
                                bytes.as_ptr().add(offset),
                                output.address().cast::<u8>().add(range.start),
                                range.len(),
                            );
                            offset += range.len();
                        }
                        assert_eq!(offset, bytes.len());
                    }
                    assert!(out.finish().is_err());
                    drop(allocations); // Registration owners must leave before publication.
                    Ok(())
                })
            }
            .unwrap();
        }
        for (column, bytes) in out.finish().unwrap().iter().enumerate() {
            let expected: Vec<_> = out.fields[column]
                .sizes
                .iter()
                .enumerate()
                .flat_map(|(row, &size)| vec![(column * 41 + row) as u8; size])
                .collect();
            assert_eq!(*bytes, expected);
        }
    }

    #[cfg(feature = "ucx")]
    #[test]
    fn prepared_peer_writes_publish_only_after_every_complete_grant() {
        for abandon_last in [false, true] {
            let out = Arc::new(
                BatchOutput::new(
                    keys(4),
                    vec![
                        field("dense", &[5; 4]),
                        field("ragged", &[0, 3, 1, 7]),
                        field("empty", &[0; 4]),
                    ],
                    vec![(0, 4)],
                )
                .unwrap(),
            );
            let groups = [vec![0, 2], vec![1, 3]];
            let grants = out.begin(0, &out.keys).unwrap().split(&groups).unwrap();
            let prepared: Vec<_> = grants
                .into_iter()
                .zip(groups)
                .map(|(grant, positions)| {
                    let (_, mut response, mut payload) = reply(&out, 0, positions);
                    response.fields.reverse();
                    payload.reverse();
                    response.compact();
                    let lengths = payload.iter().map(|b| b.len()).collect::<Vec<_>>();
                    (
                        grant.prepare_registered(&mut response, &lengths).unwrap(),
                        payload,
                    )
                })
                .collect();
            assert!(out.finish().is_err());
            for (index, (write, payload)) in prepared.into_iter().enumerate() {
                if abandon_last && index == 1 {
                    drop(write);
                    break;
                }
                for (column, bytes) in write.outputs().iter().zip(payload) {
                    let mut offset = 0;
                    for range in &column.ranges {
                        // SAFETY: prepared ranges are disjoint and completely
                        // initialized here; no registration or async DMA exists.
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                bytes.as_ptr().add(offset),
                                column.address().cast::<u8>().add(range.start),
                                range.len(),
                            )
                        };
                        offset += range.len();
                    }
                    assert_eq!(offset, bytes.len());
                }
                // SAFETY: all supplied bytes were filled synchronously above.
                unsafe { write.complete() };
                if index == 0 {
                    assert!(out.finish().is_err());
                }
            }
            if abandon_last {
                assert!(out.finish().is_err());
            } else {
                for (index, bytes) in out.finish().unwrap().iter().enumerate() {
                    let expected: Vec<_> = out.fields[index]
                        .sizes
                        .iter()
                        .enumerate()
                        .flat_map(|(row, &size)| vec![(index * 41 + row) as u8; size])
                        .collect();
                    assert_eq!(*bytes, expected);
                }
            }
        }
    }

    #[cfg(feature = "ucx")]
    #[test]
    fn invalid_later_peer_revokes_prepared_siblings_before_any_write() {
        let out =
            Arc::new(BatchOutput::new(keys(4), vec![field("a", &[3; 4])], vec![(0, 4)]).unwrap());
        let weak = Arc::downgrade(&out);
        let mut grants = out
            .begin(0, &out.keys)
            .unwrap()
            .split(&[vec![0, 2], vec![1, 3]])
            .unwrap()
            .into_iter();
        let (_, mut response, payload) = reply(&out, 0, vec![0, 2]);
        let lengths: Vec<_> = payload.iter().map(|b| b.len()).collect();
        let first = grants
            .next()
            .unwrap()
            .prepare_registered(&mut response, &lengths)
            .unwrap();
        let (_, mut response, _) = reply(&out, 0, vec![1, 3]);
        response.keys[0] = "wrong-peer-row".into();
        assert!(
            grants
                .next()
                .unwrap()
                .prepare_registered(&mut response, &lengths)
                .is_err()
        );
        assert!(out.finish().is_err());
        drop(out);
        assert!(weak.upgrade().is_some());
        drop(first); // Validation alone never completes the first grant.
        assert!(weak.upgrade().is_none());
    }

    #[cfg(feature = "ucx")]
    #[test]
    fn prepared_registrations_preserve_validation_and_failure_ownership() {
        for corruption in 0..7 {
            let out = Arc::new(
                BatchOutput::new(
                    keys(2),
                    vec![field("a", &[3, 7]), field("b", &[2, 2])],
                    vec![(0, 2)],
                )
                .unwrap(),
            );
            let weak = Arc::downgrade(&out);
            let grant = out.begin(0, &out.keys).unwrap();
            let allocations = grant.registration_allocations().unwrap();
            let retained: Vec<_> = allocations
                .iter()
                .map(|a| Arc::downgrade(&a.allocation))
                .collect();
            let (_, mut response, payload) = reply(&out, 0, vec![0, 1]);
            let mut sizes = payload.iter().map(|p| p.len()).collect::<Vec<_>>();
            match corruption {
                0 => response.fields[0].sizes[0] += 1,
                1 => response.keys.swap(0, 1),
                2 => response.fields[1].name = response.fields[0].name.clone(),
                3 => sizes[0] += 1,
                4 => response.fields[0].shapes[0] = vec![100],
                5 => response.error = Some("source disappeared".into()),
                _ => (),
            }
            let header = rmp_serde::to_vec_named(&response).unwrap();
            let mut called = false;
            // SAFETY: no DMA; an error is returned even for valid metadata.
            let result = unsafe {
                grant.write_registered(&header, &sizes, |_| {
                    called = true;
                    Err("simulated transfer failure".into())
                })
            };
            assert!(result.is_err());
            assert_eq!(called, corruption == 6);
            assert!(out.finish().is_err());
            drop(out);
            assert!(weak.upgrade().is_none()); // Batch metadata is no longer pinned.
            assert!(retained.iter().all(|a| a.upgrade().is_some()));
            drop(allocations);
            assert!(retained.iter().all(|a| a.upgrade().is_none()));
        }
    }

    #[test]
    fn stream_validates_reordered_fields_rows_and_preserves_retained_output() {
        let mut requested = keys(6);
        requested[4] = requested[1].clone();
        let out = Arc::new(
            BatchOutput::mapped(
                requested,
                vec![
                    field("dense", &[7; 6]),
                    field("ragged", &[0, 1, 3, 0, 2, 9]),
                    field("empty", &[0; 6]),
                ],
                vec![(0, 6)],
                Some(vec![3, 0, 5, 2, 1, 4]),
            )
            .unwrap(),
        );
        let request: Vec<_> = out.order.iter().map(|&row| out.keys[row].clone()).collect();
        let (_, mut response, mut payload) = reply(&out, 0, (0..6).collect());
        response.fields.swap(0, 2);
        payload.swap(0, 2);
        response.compact();
        let header = rmp_serde::to_vec_named(&response).unwrap();
        let lengths: Vec<_> = payload.iter().map(|b| b.len()).collect();
        let bytes: Vec<_> = payload.iter().flat_map(|b| b.iter().copied()).collect();
        // SAFETY: the closure initializes every supplied byte, and checks exact
        // coverage before returning. It spawns no outstanding work.
        unsafe {
            out.begin(0, &request)
                .unwrap()
                .write_stream(&header, &lengths, |slices| {
                    let mut source = bytes.iter().copied();
                    for slice in slices {
                        for byte in slice {
                            byte.write(source.next().unwrap());
                        }
                    }
                    assert!(source.next().is_none());
                    Ok(())
                })
        }
        .unwrap();
        let result = out.finish().unwrap();
        for (column, bytes) in result.iter().enumerate() {
            let expected: Vec<_> = out.fields[column]
                .sizes
                .iter()
                .enumerate()
                .flat_map(|(row, &size)| vec![(column * 41 + row) as u8; size])
                .collect();
            assert_eq!(*bytes, expected);
        }
        drop(out);
        assert_eq!(result[0][0], 0);
    }

    #[test]
    fn stream_rejects_bad_metadata_before_writes_and_never_publishes_partial_output() {
        for corruption in 0..7 {
            let out = Arc::new(
                BatchOutput::new(
                    keys(2),
                    vec![field("a", &[3, 7]), field("b", &[2, 2])],
                    vec![(0, 2)],
                )
                .unwrap(),
            );
            let (_, mut response, payload) = reply(&out, 0, vec![0, 1]);
            let mut lengths: Vec<_> = payload.iter().map(|b| b.len()).collect();
            match corruption {
                0 => response.fields[0].sizes[0] += 1,
                1 => response.keys.swap(0, 1),
                2 => response.fields[1].name = response.fields[0].name.clone(),
                3 => lengths[0] += 1,
                4 => response.fields[0].shapes[0] = vec![100],
                5 => response.error = Some("missing row".into()),
                _ => (),
            }
            let header = rmp_serde::to_vec_named(&response).unwrap();
            let mut called = false;
            // SAFETY: closure never returns success, even after a partial copy.
            let result = unsafe {
                out.begin(0, &out.keys)
                    .unwrap()
                    .write_stream(&header, &lengths, |mut slices| {
                        called = true;
                        slices[0][0].write(71);
                        Err("partial receive".into())
                    })
            };
            assert!(result.is_err());
            assert_eq!(called, corruption == 6);
            assert!(out.finish().is_err());
        }
    }

    #[test]
    fn split_and_nested_grants_keep_reordered_ragged_rows_disjoint() {
        let mut requested = keys(6);
        requested[4] = requested[1].clone();
        let out = Arc::new(
            BatchOutput::mapped(
                requested,
                vec![
                    field("x", &[5; 6]),
                    field("ragged", &[1, 0, 3, 0, 5, 2]),
                    field("empty", &[0; 6]),
                ],
                vec![(0, 6)],
                Some(vec![3, 0, 5, 2, 1, 4]),
            )
            .unwrap(),
        );
        let request: Vec<_> = out.order.iter().map(|&row| out.keys[row].clone()).collect();
        let mut children = out
            .begin(0, &request)
            .unwrap()
            .split(&[vec![4, 1, 5], vec![3, 0, 2]])
            .unwrap();
        let last = children.pop().unwrap();
        let grandchildren = children
            .pop()
            .unwrap()
            .split(&[vec![2, 0], vec![1]])
            .unwrap();
        let copies = Arc::new(CopyExecutor::new(3).unwrap());
        let workers: Vec<_> = grandchildren
            .into_iter()
            .zip([vec![5, 4], vec![1]])
            .map(|(grant, positions)| {
                let packet = reply_packet(&out, positions);
                let copies = Arc::clone(&copies);
                std::thread::spawn(move || grant.write_packet(packet, &copies).unwrap())
            })
            .collect();
        for worker in workers {
            worker.join().unwrap();
        }
        assert!(out.finish().is_err());
        last.write_packet(reply_packet(&out, vec![3, 0, 2]), &copies)
            .unwrap();
        for (column, bytes) in out.finish().unwrap().iter().enumerate() {
            let expected: Vec<_> = out.fields[column]
                .sizes
                .iter()
                .enumerate()
                .flat_map(|(row, &size)| vec![(column * 41 + row) as u8; size])
                .collect();
            assert_eq!(*bytes, expected);
        }
        assert!(out.finish().is_err());
    }

    #[test]
    fn invalid_partitions_and_failed_children_never_complete_the_chunk() {
        for groups in [
            vec![],
            vec![vec![], vec![0, 1]],
            vec![vec![0]],
            vec![vec![0], vec![0]],
            vec![vec![0], vec![2]],
        ] {
            let out = Arc::new(
                BatchOutput::new(keys(2), vec![field("x", &[1, 1])], vec![(0, 2)]).unwrap(),
            );
            assert!(out.begin(0, &out.keys).unwrap().split(&groups).is_err());
            assert!(out.finish().is_err());
            assert!(out.begin(0, &out.keys).is_err());
        }
        for malformed in [false, true] {
            let out = Arc::new(
                BatchOutput::new(keys(2), vec![field("x", &[1, 1])], vec![(0, 2)]).unwrap(),
            );
            let mut children = out
                .begin(0, &out.keys)
                .unwrap()
                .split(&[vec![0], vec![1]])
                .unwrap();
            let second = children.pop().unwrap();
            children
                .pop()
                .unwrap()
                .write_packet(reply_packet(&out, vec![0]), &CopyExecutor::new(1).unwrap())
                .unwrap();
            assert!(out.finish().is_err());
            if malformed {
                // A sibling's valid response is not authority to write this child.
                assert!(
                    second
                        .write_packet(reply_packet(&out, vec![0]), &CopyExecutor::new(1).unwrap())
                        .is_err()
                );
            } else {
                drop(second);
            }
            assert!(out.finish().is_err());
        }
    }

    #[test]
    fn shared_replies_feed_final_output_without_materializing_field_buffers() {
        use crate::buffers::Frame;
        let out = Arc::new(
            BatchOutput::new(
                keys(4),
                vec![
                    field("dense", &[17; 4]),
                    field("ragged", &[3, 0, 9, 1]),
                    field("empty", &[0; 4]),
                ],
                vec![(0, 4)],
            )
            .unwrap(),
        );
        let mut replies = vec![reply(&out, 0, vec![2, 0]), reply(&out, 0, vec![3, 1])];
        let mut owners = vec![];
        for (_, _, frames) in &mut replies {
            let lengths: Vec<_> = frames.iter().map(|f| f.len()).collect();
            let bytes: Vec<_> = frames.iter().flat_map(|f| f.iter().copied()).collect();
            *frames = Frame::split_payload(bytes, &lengths).unwrap();
            let Frame::Shared { owner, .. } = &frames[0] else {
                unreachable!()
            };
            owners.push(Arc::downgrade(owner));
            assert_eq!(Arc::strong_count(owner), 2); // Empty column has no owner.
        }
        let grant = out.begin(0, &out.keys).unwrap();
        // The copy plans borrow directly from the response owners, including
        // reordered rows; no per-field materialization is permitted here.
        let plans = grant.plans(&replies).unwrap();
        assert_eq!(
            plans[0].pieces()[0].as_ptr(),
            replies[0].2[0][17..].as_ptr()
        );
        drop(plans);
        grant
            .write(&replies, &CopyExecutor::new(3).unwrap())
            .unwrap();
        drop(replies);
        assert!(owners.iter().all(|owner| owner.upgrade().is_none()));
        for (column, bytes) in out.finish().unwrap().iter().enumerate() {
            let expected: Vec<_> = out.fields[column]
                .sizes
                .iter()
                .enumerate()
                .flat_map(|(row, &size)| vec![(column * 41 + row) as u8; size])
                .collect();
            assert_eq!(*bytes, expected);
        }
    }

    #[test]
    fn mapped_chunks_restore_logical_rows_with_disjoint_concurrent_writes() {
        let order = vec![8, 0, 5, 2, 9, 1, 6, 3, 10, 4, 11, 7];
        let sizes = [1, 0, 5, 8, 3, 6, 2, 7, 0, 4, 9, 1];
        let out = Arc::new(
            BatchOutput::mapped(
                keys(12),
                vec![field("dense", &[23; 12]), field("ragged", &sizes)],
                vec![(0, 4), (4, 8), (8, 12)],
                Some(order),
            )
            .unwrap(),
        );
        let pool = CopyExecutor::new(3).unwrap();
        std::thread::scope(|scope| {
            for chunk in 0..3 {
                let out = &out;
                let pool = &pool;
                scope.spawn(move || {
                    let request: Vec<_> = out.order[out.ranges[chunk].clone()]
                        .iter()
                        .map(|&r| out.keys[r].clone())
                        .collect();
                    let replies =
                        vec![reply(out, chunk, vec![2, 0]), reply(out, chunk, vec![3, 1])];
                    out.begin(chunk, &request)
                        .unwrap()
                        .write(&replies, pool)
                        .unwrap();
                });
            }
        });
        for (column, bytes) in out.finish().unwrap().iter().enumerate() {
            let expected: Vec<_> = out.fields[column]
                .sizes
                .iter()
                .enumerate()
                .flat_map(|(r, &n)| vec![(column * 41 + r) as u8; n])
                .collect();
            assert_eq!(*bytes, expected);
        }
        for bad in [vec![0, 0], vec![0], vec![0, 2]] {
            assert!(
                BatchOutput::mapped(keys(2), vec![field("x", &[1, 1])], vec![(0, 2)], Some(bad))
                    .is_err()
            );
        }
    }

    #[test]
    fn concurrent_reordered_ragged_chunks_fill_only_their_final_ranges() {
        let sizes: Vec<_> = (0..48).map(|r| (r % 7) * 101).collect();
        let schema = vec![
            field("dense", &[7001; 48]),
            field("ragged", &sizes),
            field("empty", &[0; 48]),
        ];
        let out = Arc::new(
            BatchOutput::new(
                keys(48),
                schema,
                (0..8).map(|i| (i * 6, (i + 1) * 6)).collect(),
            )
            .unwrap(),
        );
        let pool = Arc::new(CopyExecutor::new(4).unwrap());
        std::thread::scope(|scope| {
            for chunk in 0..8 {
                let (out, pool) = (out.clone(), pool.clone());
                scope.spawn(move || {
                    let replies = vec![
                        reply(&out, chunk, vec![5, 1, 3]),
                        reply(&out, chunk, vec![0, 4, 2]),
                    ];
                    out.begin(chunk, &out.keys[chunk * 6..chunk * 6 + 6])
                        .unwrap()
                        .write(&replies, &pool)
                        .unwrap();
                });
            }
        });
        let columns = out.finish().unwrap();
        for (index, bytes) in columns.iter().enumerate() {
            let expected: Vec<_> = out.fields[index]
                .sizes
                .iter()
                .enumerate()
                .flat_map(|(row, &n)| vec![(index * 41 + row) as u8; n])
                .collect();
            assert_eq!(*bytes, expected);
        }
        assert!(out.finish().is_err());
        assert!(out.begin(0, &out.keys[..6]).is_err());
    }

    #[test]
    fn abandoned_or_failed_grants_never_publish_uninitialized_output() {
        let out = Arc::new(
            BatchOutput::new(keys(4), vec![field("x", &[2; 4])], vec![(0, 2), (2, 4)]).unwrap(),
        );
        let grant = out.begin(0, &out.keys[..2]).unwrap();
        assert!(out.finish().is_err());
        assert!(out.begin(0, &out.keys[..2]).is_err());
        drop(grant);
        assert!(out.finish().is_err());
        assert!(out.begin(1, &out.keys[2..]).is_err());
    }

    #[test]
    fn queued_grant_keeps_allocation_alive_after_caller_drops_output() {
        let out =
            Arc::new(BatchOutput::new(keys(2), vec![field("x", &[3, 7])], vec![(0, 2)]).unwrap());
        let allocation = Arc::downgrade(&out);
        let replies = vec![reply(&out, 0, vec![1, 0])];
        let (sender, receiver) = std::sync::mpsc::channel();
        sender.send(out.begin(0, &out.keys).unwrap()).unwrap();
        drop(out);
        assert!(allocation.upgrade().is_some());
        std::thread::spawn(move || {
            let grant = receiver.recv().unwrap();
            // Retain only for validation after the consumed grant completes.
            let result = Arc::clone(&grant.chunk.output);
            grant
                .write(&replies, &CopyExecutor::new(2).unwrap())
                .unwrap();
            assert_eq!(
                result.finish().unwrap(),
                vec![vec![0, 0, 0, 1, 1, 1, 1, 1, 1, 1]]
            );
        })
        .join()
        .unwrap();
        assert!(allocation.upgrade().is_none());
    }

    #[test]
    fn dropping_a_queued_grant_fails_publication_without_freeing_other_grants() {
        let out = Arc::new(
            BatchOutput::new(keys(4), vec![field("x", &[2; 4])], vec![(0, 2), (2, 4)]).unwrap(),
        );
        let (sender, receiver) = std::sync::mpsc::channel();
        sender.send(out.begin(0, &out.keys[..2]).unwrap()).unwrap();
        let other = out.begin(1, &out.keys[2..]).unwrap();
        assert!(out.finish().is_err());
        drop(receiver);
        // Failure does not invalidate a previously issued, disjoint grant.
        let replies = vec![reply(&out, 1, vec![1, 0])];
        other
            .write(&replies, &CopyExecutor::new(1).unwrap())
            .unwrap();
        assert!(out.finish().is_err());
        assert!(out.begin(0, &out.keys[..2]).is_err());
    }

    #[test]
    fn worker_unwind_after_partial_write_never_publishes_output() {
        let out =
            Arc::new(BatchOutput::new(keys(2), vec![field("x", &[3, 7])], vec![(0, 2)]).unwrap());
        let mut grant = out.begin(0, &out.keys).unwrap();
        assert!(
            std::thread::spawn(move || {
                let mut destinations = grant.destinations();
                destinations[0][0].write(42);
                panic!("simulated receive worker failure");
            })
            .join()
            .is_err()
        );
        assert!(out.finish().is_err());
        assert!(out.begin(0, &out.keys).is_err());
    }

    #[test]
    fn validates_every_response_before_copy_and_rejects_layout_races() {
        for mode in 0..8 {
            let out = Arc::new(
                BatchOutput::new(keys(4), vec![field("x", &[2; 4])], vec![(0, 4)]).unwrap(),
            );
            let mut replies = vec![reply(&out, 0, vec![0, 2]), reply(&out, 0, vec![1, 3])];
            match mode {
                0 => {
                    let crate::buffers::Frame::Owned(bytes) = &mut replies[1].2[0] else {
                        unreachable!();
                    };
                    bytes.pop().unwrap();
                }
                1 => replies[1].1.fields[0].shapes[0] = vec![1, 2],
                2 => replies[1].1.fields[0].dtype = "int8".into(),
                3 => replies[1].0[0] = 0,
                4 => replies[1].0[0] = 4,
                5 => replies[1].1.error = Some("missing".into()),
                6 => replies[1].1.keys[0] = "wrong".into(),
                _ => {
                    replies.pop();
                }
            }
            assert!(
                out.begin(0, &out.keys)
                    .unwrap()
                    .write(&replies, &CopyExecutor::new(2).unwrap())
                    .is_err()
            );
            assert!(out.finish().is_err());
        }
    }

    #[test]
    fn rejects_overlapping_incomplete_and_overflowing_layouts() {
        for ranges in [
            vec![(0, 3), (2, 4)],
            vec![(0, 2)],
            vec![(0, 0), (0, 4)],
            vec![(0, 5)],
            vec![(1, 4)],
        ] {
            assert!(BatchOutput::new(keys(4), vec![field("x", &[2; 4])], ranges).is_err());
        }
        assert!(
            BatchOutput::new(keys(2), vec![field("x", &[usize::MAX, 1])], vec![(0, 2)]).is_err()
        );
        assert!(
            BatchOutput::new(
                keys(2),
                vec![field("x", &[1; 2]), field("x", &[1; 2])],
                vec![(0, 2)]
            )
            .is_err()
        );
    }

    fn projected_packet(grant: &WriteGrant) -> Vec<crate::buffers::Frame> {
        let out = &grant.chunk.output;
        let mut payload = vec![];
        let fields = grant
            .columns
            .iter()
            .rev()
            .map(|&column| {
                let sizes: Vec<_> = grant
                    .rows
                    .iter()
                    .map(|&row| out.fields[column].sizes[row])
                    .collect();
                payload.push(crate::buffers::Frame::Owned(
                    grant
                        .rows
                        .iter()
                        .flat_map(|&row| {
                            vec![(column * 41 + row) as u8; out.fields[column].sizes[row]]
                        })
                        .collect(),
                ));
                field(&out.fields[column].name, &sizes)
            })
            .collect();
        let mut response = Response {
            keys: grant
                .rows
                .iter()
                .map(|&row| out.keys[row].clone())
                .collect(),
            fields,
            ..Default::default()
        };
        response.compact();
        crate::protocol::reply(response, payload)
    }

    #[test]
    fn row_and_column_grants_write_disjoint_ragged_outputs_in_any_completion_order() {
        let out = Arc::new(
            BatchOutput::mapped(
                vec!["same".into(), "other".into(), "same".into(), "last".into()],
                vec![
                    field("x", &[3, 0, 7, 1]),
                    field("y", &[2, 5, 0, 3]),
                    field("empty", &[0; 4]),
                ],
                vec![(0, 4)],
                Some(vec![2, 0, 3, 1]),
            )
            .unwrap(),
        );
        let request: Vec<_> = out.order.iter().map(|&row| out.keys[row].clone()).collect();
        let mut children = out
            .begin(0, &request)
            .unwrap()
            .split_by(&[vec![2, 0], vec![3, 1]], &[vec![2, 0], vec![1]])
            .unwrap();
        assert_eq!(
            children
                .iter()
                .map(|g| (&g.rows, &g.columns))
                .collect::<Vec<_>>(),
            vec![
                (&vec![3, 2], &vec![2, 0]),
                (&vec![3, 2], &vec![1]),
                (&vec![1, 0], &vec![2, 0]),
                (&vec![1, 0], &vec![1])
            ]
        );
        let last = children.pop().unwrap();
        // Split a projected child again; column positions are relative to it.
        let projected = children
            .remove(0)
            .split_by(&[vec![1, 0]], &[vec![1], vec![0]])
            .unwrap();
        children.extend(projected);
        let copies = Arc::new(CopyExecutor::new(3).unwrap());
        let workers: Vec<_> = children
            .into_iter()
            .enumerate()
            .map(|(index, grant)| {
                let mut packet = projected_packet(&grant);
                let copies = Arc::clone(&copies);
                std::thread::spawn(move || {
                    if index % 2 == 0 {
                        grant.write_packet(packet, &copies).unwrap();
                    } else {
                        let header = packet.remove(0);
                        let lengths: Vec<_> = packet.iter().map(|p| p.len()).collect();
                        let bytes: Vec<_> = packet.iter().flat_map(|p| p.iter().copied()).collect();
                        // Every validated destination is initialized and no borrow
                        // escapes. Exercise the same ownership boundary as DMA.
                        unsafe {
                            grant.write_stream(&header, &lengths, |slices| {
                                let mut offset = 0;
                                for slice in slices {
                                    for byte in slice {
                                        byte.write(bytes[offset]);
                                        offset += 1;
                                    }
                                }
                                assert_eq!(offset, bytes.len());
                                Ok(())
                            })
                        }
                        .unwrap();
                    }
                })
            })
            .collect();
        for worker in workers {
            worker.join().unwrap();
        }
        assert!(out.finish().is_err());
        let packet = projected_packet(&last);
        last.write_packet(packet, &copies).unwrap();
        for (column, bytes) in out.finish().unwrap().iter().enumerate() {
            let expected: Vec<_> = out.fields[column]
                .sizes
                .iter()
                .enumerate()
                .flat_map(|(row, &n)| vec![(column * 41 + row) as u8; n])
                .collect();
            assert_eq!(*bytes, expected);
        }
        assert!(out.finish().is_err());
    }

    #[test]
    fn invalid_field_partitions_and_cross_column_responses_never_publish() {
        for groups in [
            vec![],
            vec![vec![]],
            vec![vec![0]],
            vec![vec![0], vec![0]],
            vec![vec![0], vec![2]],
        ] {
            let out = Arc::new(
                BatchOutput::new(
                    keys(2),
                    vec![field("x", &[1; 2]), field("y", &[1; 2])],
                    vec![(0, 2)],
                )
                .unwrap(),
            );
            assert!(
                out.begin(0, &out.keys)
                    .unwrap()
                    .split_by(&[vec![0, 1]], &groups)
                    .is_err()
            );
            assert!(out.finish().is_err());
        }
        let out = Arc::new(
            BatchOutput::new(
                keys(2),
                vec![field("x", &[1; 2]), field("y", &[1; 2])],
                vec![(0, 2)],
            )
            .unwrap(),
        );
        let mut children = out
            .begin(0, &out.keys)
            .unwrap()
            .split_by(&[vec![0, 1]], &[vec![0], vec![1]])
            .unwrap();
        let wrong = projected_packet(&children[1]);
        let x = children.remove(0);
        let lengths: Vec<_> = wrong.iter().skip(1).map(|p| p.len()).collect();
        // A same-size, otherwise valid sibling response must fail before writes.
        let attempted = std::sync::atomic::AtomicBool::new(false);
        assert!(
            unsafe {
                x.write_stream(&wrong[0], &lengths, |_| {
                    attempted.store(true, std::sync::atomic::Ordering::SeqCst);
                    Err("must never write".into())
                })
            }
            .is_err()
        );
        assert!(!attempted.load(std::sync::atomic::Ordering::SeqCst));
        let y = children.pop().unwrap();
        let packet = projected_packet(&y);
        y.write_packet(packet, &CopyExecutor::new(1).unwrap())
            .unwrap();
        assert!(out.finish().is_err());
    }

    #[test]
    fn dropping_or_partially_filling_one_column_fails_the_whole_output() {
        for partial in [false, true] {
            let out = Arc::new(
                BatchOutput::new(
                    keys(2),
                    vec![field("x", &[1; 2]), field("y", &[1; 2])],
                    vec![(0, 2)],
                )
                .unwrap(),
            );
            let mut children = out
                .begin(0, &out.keys)
                .unwrap()
                .split_by(&[vec![0, 1]], &[vec![0], vec![1]])
                .unwrap();
            let failed = children.pop().unwrap();
            if partial {
                let packet = projected_packet(&failed);
                assert!(
                    unsafe {
                        failed.write_stream(&packet[0], &[2], |mut slices| {
                            slices[0][0].write(55);
                            Err("receive stopped".into())
                        })
                    }
                    .is_err()
                );
            } else {
                drop(failed);
            }
            let other = children.pop().unwrap();
            let packet = projected_packet(&other);
            other
                .write_packet(packet, &CopyExecutor::new(1).unwrap())
                .unwrap();
            assert!(out.finish().is_err());
        }
    }
}
