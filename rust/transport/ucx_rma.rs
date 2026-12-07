// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

//! Request-scoped source exports and direct writes into owned final columns.
use super::*;
use crate::{
    copy_executor::CopyExecutor,
    output::{OutputAllocation, ReadError, WriteGrant},
    protocol::{Request, Response},
    server::PreparedReply,
    simple_storage::ColumnReadLease,
};
use serde::{Deserialize, Serialize};
use std::{
    cell::Cell,
    collections::{BTreeMap, VecDeque},
    ops::Range,
    rc::Rc,
    time::Instant,
};

#[path = "ucx_rma_owner.rs"]
mod owner;
use owner::{PreparedReads, ReadEngine, ReadLease};
#[path = "ucx_read_plan.rs"]
mod read_plan;
use read_plan::ReadPlan;

#[cfg(test)]
#[path = "ucx_rma_group_tests.rs"]
mod group_tests;

#[cfg(all(test, target_os = "linux"))]
mod registration_probe {
    use crate::output::RegisteredOutput;
    include!("../../scripts/diagnostics/get_registration_probe.rs");
}

#[derive(Clone, Copy)]
pub(super) struct Budget {
    bytes: usize,
    operations: usize,
}
impl Budget {
    pub(super) fn new(window_bytes: usize) -> Result<Self> {
        let bytes = window_bytes;
        if bytes == 0 {
            return Err("direct RMA requires positive per-owner byte credit".into());
        }
        let operations = std::env::var("TQ_UCX_READ_OPERATIONS")
            .unwrap_or_else(|_| "128".into())
            .parse::<usize>()
            .map_err(|_| "invalid TQ_UCX_READ_OPERATIONS")?;
        if !(1..=4096).contains(&operations) {
            return Err("TQ_UCX_READ_OPERATIONS must be 1..4096".into());
        }
        Ok(Self { bytes, operations })
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Read {
    target: *mut c_void,
    length: usize,
    local: *mut c_void,
    remote: *mut c_void,
    source_offset: usize,
}
#[repr(C)]
#[derive(Default)]
struct Stats {
    submitted: usize,
    completed: usize,
    bytes: usize,
    peak_operations: usize,
    peak_bytes: usize,
}
unsafe extern "C" {
    fn tq_ucx_rma_supported() -> c_int;
    fn tq_ucx_region_pack(
        channel: *mut c_void,
        region: *mut c_void,
        key: *mut *mut c_void,
        length: *mut usize,
    ) -> c_int;
    fn tq_ucx_key_release(key: *mut c_void);
    fn tq_ucx_remote_unpack(
        channel: *mut c_void,
        key: *const c_void,
        address: u64,
        length: usize,
        remote: *mut *mut c_void,
    ) -> c_int;
    fn tq_ucx_remote_release(remote: *mut c_void);
}
pub(super) fn supported() -> bool {
    unsafe { tq_ucx_rma_supported() != 0 }
}

#[derive(Clone, PartialEq, Serialize, Deserialize)]
struct RegionDescriptor {
    address: u64,
    length: usize,
    key: rmpv::Value,
}
#[derive(Serialize, Deserialize)]
struct SourceSpan {
    region: usize,
    offset: usize,
    length: usize,
}
#[derive(Serialize, Deserialize)]
struct Descriptor {
    version: u32,
    response: Response,
    regions: Vec<RegionDescriptor>,
    payload: Vec<Vec<SourceSpan>>,
}

// A source may be read as soon as its descriptor leaves this process. Close the
// endpoint before its registrations drop if ACK handling fails or unwinds.
struct Export {
    channel: Arc<Channel>,
    regions: Vec<registered::RegisteredRegion<'static>>,
    window: Option<Box<receive::CachedWindow>>,
    published: bool,
}
impl Drop for Export {
    fn drop(&mut self) {
        if self.published {
            unsafe { tq_ucx_fail(self.channel.as_ptr()) };
        }
    }
}

fn export(
    channel: &Arc<Channel>,
    request: &Request,
    columns: &[&ColumnReadLease],
    registrations: Option<&crate::read_snapshot::RegistrationRanges>,
) -> Result<(Export, Descriptor)> {
    #[cfg(test)]
    group_tests::before_source_map()?;
    let planning = trace::Span::new(
        "ucx.rma.source_plan",
        columns.iter().map(|c| c.payload_bytes as u64).sum(),
    );
    let mut source = Export {
        channel: Arc::clone(channel),
        regions: vec![],
        window: None,
        published: false,
    };
    let mut owners = BTreeMap::<usize, (Arc<Vec<u8>>, Vec<Range<usize>>)>::new();
    for column in columns {
        for frame in &column.ranges {
            let Frame::Shared { owner, range } = frame else {
                return Err("RMA source must retain its original slab".into());
            };
            let entry = owners
                .entry(Arc::as_ptr(owner) as usize)
                .or_insert_with(|| (Arc::clone(owner), vec![]));
            entry.1.push(range.clone());
        }
    }
    let mut spans = BTreeMap::<usize, Vec<(Range<usize>, usize)>>::new();
    let mut regions = vec![];
    for (id, (owner, ranges)) in owners {
        let ranges = if let Some(registrations) = registrations {
            registrations
                .get(&id)
                .ok_or("source allocation absent from snapshot")?
                .iter()
                .filter(|cover| {
                    ranges
                        .iter()
                        .any(|r| cover.start <= r.start && r.end <= cover.end)
                })
                .cloned()
                .collect()
        } else {
            contiguous_ranges(ranges)
        };
        for range in ranges {
            let mapped = registered::RegisteredRegion::owned(
                Arc::clone(channel),
                Arc::clone(&owner),
                range.clone(),
            )?;
            let buffer = mapped.send_buffer(range.clone())?;
            let index = regions.len();
            regions.push(pack_region(channel, buffer)?);
            spans.entry(id).or_default().push((range, index));
            source.regions.push(mapped);
        }
    }
    let mut payload = vec![];
    let mut fields = vec![];
    for column in columns {
        let mut parts = vec![];
        for frame in &column.ranges {
            let Frame::Shared { owner, range } = frame else {
                unreachable!()
            };
            let (span, index) = spans[&(Arc::as_ptr(owner) as usize)]
                .iter()
                .find(|(span, _)| span.start <= range.start && range.end <= span.end)
                .ok_or("source range has no covering registration")?;
            parts.push(SourceSpan {
                region: *index,
                offset: range.start - span.start,
                length: range.len(),
            });
        }
        fields.push(column.field.clone());
        payload.push(parts);
    }
    let mut response = Response {
        keys: request.keys.clone(),
        fields,
        ..Default::default()
    };
    if request.compact_fields {
        response.compact();
    }
    planning.finish(0);
    Ok((
        source,
        Descriptor {
            version: 1,
            response,
            regions,
            payload,
        },
    ))
}

fn pack_region(channel: &Channel, buffer: Buffer) -> Result<RegionDescriptor> {
    let mut key = std::ptr::null_mut();
    let mut length = 0;
    check(unsafe { tq_ucx_region_pack(channel.as_ptr(), buffer.region, &mut key, &mut length) })?;
    if key.is_null() || length == 0 || length > protocol::MAX_BYTES {
        if !key.is_null() {
            unsafe { tq_ucx_key_release(key) };
        }
        return Err("invalid packed UCX key".into());
    }
    let packed = unsafe { std::slice::from_raw_parts(key.cast::<u8>(), length) }.to_vec();
    unsafe { tq_ucx_key_release(key) };
    Ok(RegionDescriptor {
        address: buffer.data as usize as u64,
        length: buffer.length,
        key: rmpv::Value::Binary(packed),
    })
}

fn export_window(
    channel: &Arc<Channel>,
    request: &Request,
    columns: &[&ColumnReadLease],
    mut window: Box<receive::CachedWindow>,
) -> Result<(Export, Descriptor)> {
    let total = columns
        .iter()
        .map(|column| column.payload_bytes)
        .sum::<usize>();
    let copying = trace::Span::new("ucx.rma.source_window_copy", total as u64);
    let target = window.region.bytes_mut()?;
    let mut offset = 0;
    let mut payload = vec![];
    for column in columns {
        let start = offset;
        for frame in &column.ranges {
            let end = offset + frame.len();
            target
                .get_mut(offset..end)
                .ok_or("source exceeds cached window")?
                .copy_from_slice(frame);
            offset = end;
        }
        if offset - start != column.payload_bytes {
            return Err("source column length mismatch".into());
        }
        payload.push(if start == offset {
            vec![]
        } else {
            vec![SourceSpan {
                region: 0,
                offset: start,
                length: offset - start,
            }]
        });
    }
    copying.finish(0);
    let region = pack_region(channel, window.region.send_buffer(0..total)?)?;
    let mut response = Response {
        keys: request.keys.clone(),
        fields: columns.iter().map(|column| column.field.clone()).collect(),
        ..Default::default()
    };
    if request.compact_fields {
        response.compact();
    }
    Ok((
        Export {
            channel: Arc::clone(channel),
            regions: vec![],
            window: Some(window),
            published: false,
        },
        Descriptor {
            version: 1,
            response,
            regions: vec![region],
            payload,
        },
    ))
}

struct RemoteKey {
    _channel: Arc<Channel>,
    handle: NonNull<c_void>,
    descriptor: RegionDescriptor,
}
impl Drop for RemoteKey {
    fn drop(&mut self) {
        unsafe { tq_ucx_remote_release(self.handle.as_ptr()) };
    }
}
impl RemoteKey {
    fn new(channel: &Arc<Channel>, descriptor: &RegionDescriptor) -> Result<Rc<Self>> {
        let rmpv::Value::Binary(key) = &descriptor.key else {
            return Err("RMA key must be binary".into());
        };
        if key.is_empty()
            || descriptor.length == 0
            || descriptor
                .address
                .checked_add(descriptor.length as u64)
                .is_none()
        {
            return Err("invalid remote region".into());
        }
        let span = trace::Span::new("ucx.rma.key_unpack", key.len() as u64);
        let mut handle = std::ptr::null_mut();
        check(unsafe {
            tq_ucx_remote_unpack(
                channel.as_ptr(),
                key.as_ptr().cast(),
                descriptor.address,
                descriptor.length,
                &mut handle,
            )
        })?;
        let key = Rc::new(Self {
            _channel: Arc::clone(channel),
            handle: NonNull::new(handle).ok_or("empty UCX remote key")?,
            descriptor: descriptor.clone(),
        });
        span.finish(0);
        #[cfg(test)]
        group_tests::unpacked_key();
        Ok(key)
    }
}

struct Target {
    channel: Arc<Channel>,
    owner: Option<OutputAllocation>,
    // Only the serialized owner initializes this handle; leases retain it
    // through DMA and copies, even when another window initializes later.
    handle: Cell<Option<NonNull<c_void>>>,
}
impl Target {
    fn retain(channel: &Arc<Channel>, owner: OutputAllocation) -> Self {
        Self {
            channel: Arc::clone(channel),
            owner: Some(owner),
            handle: Cell::new(None),
        }
    }

    #[cfg(test)]
    fn new(channel: &Arc<Channel>, owner: OutputAllocation) -> Result<Self> {
        let target = Self::retain(channel, owner);
        target.map()?;
        Ok(target)
    }
    fn map(&self) -> Result<()> {
        let owner = self.owner.as_ref().unwrap();
        if self.handle.get().is_some() || owner.len() == 0 {
            return Ok(());
        }
        #[cfg(test)]
        group_tests::mapped_target(owner.len());
        let mut handle = std::ptr::null_mut();
        let span = trace::Span::new("ucx.rma.output_map", owner.len() as u64);
        check(unsafe {
            tq_ucx_region_map(
                self.channel.as_ptr(),
                owner.address(),
                owner.len(),
                &mut handle,
            )
        })?;
        self.handle.set(Some(
            NonNull::new(handle).ok_or("empty output registration")?,
        ));
        span.finish(0);
        Ok(())
    }
    fn unmap(&mut self) -> Result<()> {
        if let Some(handle) = self.handle.take() {
            #[cfg(test)]
            group_tests::before_unmap();
            let span = trace::Span::new(
                "ucx.rma.output_unmap",
                self.owner.as_ref().map_or(0, |owner| owner.len() as u64),
            );
            let status = unsafe { tq_ucx_region_unmap(self.channel.as_ptr(), handle.as_ptr()) };
            span.finish(status);
            if status != 0 {
                // Retain both allocation and native context on unmap failure.
                std::mem::forget(self.owner.take());
                std::mem::forget(Arc::clone(&self.channel));
                return check(status);
            }
        }
        Ok(())
    }
}
impl Drop for Target {
    fn drop(&mut self) {
        if let Err(error) = self.unmap() {
            eprintln!("RMA output retained after unmap failure: {error}");
        }
    }
}

struct Targets {
    columns: Vec<Target>,
    windows: Vec<Target>,
}

impl Targets {
    fn new(channel: &Arc<Channel>, allocations: Vec<OutputAllocation>) -> Self {
        let columns = allocations
            .into_iter()
            .map(|a| Target::retain(channel, a))
            .collect();
        Self {
            columns,
            windows: vec![],
        }
    }

    fn map(&mut self, bytes: usize, buffers: Option<&Arc<BufferPool>>) -> Result<()> {
        // Output ownership and in-flight Read credit have separate lifetimes.
        // Map the existing final columns; no additional payload allocation.
        let direct = self
            .columns
            .iter()
            .enumerate()
            .try_for_each(|(_index, target)| {
                #[cfg(test)]
                group_tests::before_output_map(_index)?;
                target.map()
            });
        if direct.is_ok() {
            return Ok(());
        }
        // No DMA has started. Release partial mappings before falling back to
        // the existing bounded windows when final-output registration fails.
        for target in &mut self.columns {
            target.unmap()?;
        }
        trace::record(
            "ucx.rma.output_fallback",
            trace::now(),
            0,
            bytes as u64,
            1,
            [0; 4],
        );
        let channel = &self
            .columns
            .first()
            .ok_or("missing output allocation")?
            .channel;
        for length in [bytes / 2, bytes - bytes / 2]
            .into_iter()
            .filter(|&n| n > 0)
        {
            self.windows.push(Target::retain(
                channel,
                OutputAllocation::scratch(length, buffers)?,
            ));
        }
        // Register the second slot only after the first native Read is posted.
        self.windows[0].map().map_err(|error| {
            format!(
                "output registration failed: {}; fallback: {error}",
                direct.unwrap_err()
            )
        })
    }

    fn unmap(&mut self) -> Result<()> {
        for target in self.columns.iter_mut().chain(&mut self.windows) {
            target.unmap()?;
        }
        Ok(())
    }
}

fn lengths(descriptor: &Descriptor) -> Result<Vec<usize>> {
    if descriptor.version != 1 {
        return Err("unsupported RMA descriptor version".into());
    }
    descriptor
        .payload
        .iter()
        .map(|parts| {
            parts.iter().try_fold(0usize, |total, part| {
                let region = descriptor
                    .regions
                    .get(part.region)
                    .ok_or("invalid source region index")?;
                if part.length == 0
                    || part.offset > region.length
                    || part.length > region.length - part.offset
                {
                    return Err("invalid source span".into());
                }
                total
                    .checked_add(part.length)
                    .ok_or_else(|| "RMA column byte overflow".into())
            })
        })
        .collect()
}

// Two windows per peer allow one to replenish while another remains in flight.
// This bounds queued metadata; native operation/byte credits remain owner-wide.
const PEER_WINDOWS: usize = 2;

struct PendingDescriptor {
    endpoint: usize,
    grant: WriteGrant,
    context: trace::Context,
    wait: trace::Span,
    receiver: control_receive::ResponseReceive,
}

struct PeerRead {
    endpoint: usize,
    context: trace::Context,
    lease: Rc<ReadLease>,
    plan: Option<ReadPlan>,
    metadata: Option<control_receive::Permit>,
    tickets: VecDeque<PendingWindow>,
    deadline: Instant,
    bytes: usize,
    ordinal: usize,
    completed_bytes: usize,
    completed_reads: usize,
}

struct PendingWindow {
    ticket: owner::Ticket,
    slot: Option<usize>,
    destinations: Vec<Read>,
}

struct PendingCopy {
    slot: usize,
    result: std::sync::mpsc::Receiver<Result<()>>,
    context: trace::Context,
    deadline: Instant,
}

// Receive slots belong to the whole group. A slot returns only after its CPU
// copy finishes, even when a later wave has already started reading.
struct CopyCompletions {
    available: Vec<usize>,
    pending: Vec<PendingCopy>,
}

impl CopyCompletions {
    fn poll(&mut self) -> Result<()> {
        let mut index = 0;
        while index < self.pending.len() {
            match self.pending[index].result.try_recv() {
                Ok(result) => {
                    result?;
                    self.available.push(self.pending.swap_remove(index).slot);
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => index += 1,
                Err(_) => return Err("RMA output copy stopped".into()),
            }
        }
        Ok(())
    }

    fn wait(&mut self) -> Result<()> {
        let copy = self.pending.remove(0);
        let _context = trace::enter(copy.context);
        let span = trace::Span::new("ucx.rma.copy_wait", 0);
        let remaining = copy
            .deadline
            .checked_duration_since(Instant::now())
            .ok_or("RMA output copy deadline expired")?;
        copy.result
            .recv_timeout(remaining)
            .map_err(|error| format!("RMA output copy failed: {error}"))??;
        self.available.push(copy.slot);
        span.finish(0);
        Ok(())
    }
}

impl PeerRead {
    fn finish_ready<'scope>(
        &mut self,
        engine: &mut ReadEngine,
        copying: &mut CopyCompletions,
        copies: &'scope CopyExecutor,
        scope: &rayon::Scope<'scope>,
    ) -> Result<()> {
        // Return completed windows before preparing or admitting replacement work.
        let mut pending = VecDeque::new();
        while let Some(window) = self.tickets.pop_front() {
            if let Some(completed) = engine.take_ready(&window.ticket)? {
                if !Rc::ptr_eq(&completed.job.lease, &self.lease) {
                    return Err("Read window completed for another peer".into());
                }
                if let Some(slot) = window.slot {
                    let target = &self.lease.targets.windows[slot];
                    // SAFETY: completion drained all writes into this exclusive
                    // slot. The cursor issued each final destination once; the
                    // outer scope joins all copies before any lease can drop.
                    let source = unsafe {
                        std::slice::from_raw_parts(
                            target.owner.as_ref().unwrap().address().cast::<u8>(),
                            completed.stats.bytes,
                        )
                    };
                    let destinations = window
                        .destinations
                        .iter()
                        .map(|read| unsafe {
                            std::slice::from_raw_parts_mut(
                                read.target.cast::<std::mem::MaybeUninit<u8>>(),
                                read.length,
                            )
                        })
                        .collect();
                    let (done, ticket) = std::sync::mpsc::channel();
                    let context = self.context;
                    #[cfg(test)]
                    let gate = group_tests::copy_gate();
                    scope.spawn(move |_| {
                        let _context = trace::enter(context);
                        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            #[cfg(test)]
                            if let Some(gate) = &gate {
                                gate.wait()?;
                            }
                            copies.scatter(source, destinations, "output.copy_worker")
                        }))
                        .unwrap_or_else(|_| Err("RMA output copy panicked".into()));
                        #[cfg(test)]
                        drop(gate);
                        let _ = done.send(result);
                    });
                    copying.pending.push(PendingCopy {
                        slot,
                        result: ticket,
                        context,
                        deadline: self.deadline,
                    });
                }
                self.completed_bytes = self
                    .completed_bytes
                    .checked_add(completed.stats.bytes)
                    .ok_or("Read completed byte overflow")?;
                self.completed_reads = self
                    .completed_reads
                    .checked_add(completed.stats.completed)
                    .ok_or("Read completed count overflow")?;
                completed.emit();
                #[cfg(test)]
                group_tests::completed_window();
            } else {
                pending.push_back(window);
            }
        }
        self.tickets = pending;
        Ok(())
    }

    fn advance(
        &mut self,
        engine: &mut ReadEngine,
        operations: usize,
        available: &mut Vec<usize>,
    ) -> Result<()> {
        // At most one bounded plan window per owner turn for this peer.
        if self.tickets.len() < PEER_WINDOWS
            && let Some(plan) = &mut self.plan
        {
            let slot = if self.lease.targets.windows.is_empty() {
                None
            } else {
                let Some(slot) = available.pop() else {
                    return Ok(());
                };
                Some(slot)
            };
            let capacity = slot.map_or(usize::MAX, |slot| {
                self.lease.targets.windows[slot]
                    .owner
                    .as_ref()
                    .unwrap()
                    .len()
            });
            let mut reads = plan.window(operations, capacity)?;
            let mut destinations = vec![];
            if let Some(slot) = slot {
                let target = &self.lease.targets.windows[slot];
                if target.handle.get().is_none() {
                    engine.poll()?;
                    #[cfg(test)]
                    group_tests::before_lazy_map(engine.stats()?.submitted)?;
                    target.map()?;
                }
                let mut offset = 0;
                destinations = reads;
                reads = Vec::with_capacity(destinations.len());
                for destination in &destinations {
                    let read = Read {
                        target: unsafe {
                            target
                                .owner
                                .as_ref()
                                .unwrap()
                                .address()
                                .cast::<u8>()
                                .add(offset)
                        }
                        .cast(),
                        local: target.handle.get().unwrap().as_ptr(),
                        ..*destination
                    };
                    offset += read.length;
                    // Compact receive positions can merge contiguous source
                    // ranges even when final rows are scattered across columns.
                    if let Some(previous) = reads.last_mut()
                        && previous.remote == read.remote
                        && previous.source_offset + previous.length == read.source_offset
                    {
                        previous.length += read.length;
                    } else {
                        reads.push(read);
                    }
                }
            }
            if !reads.is_empty() {
                let bytes = reads
                    .iter()
                    .try_fold(0usize, |n, r| n.checked_add(r.length))
                    .ok_or("Read window byte overflow")?;
                let end = self
                    .ordinal
                    .checked_add(reads.len())
                    .ok_or("Read ordinal overflow")?;
                let attribution = (self.ordinal..end).map(|i| (self.context, i)).collect();
                let timeout = self
                    .deadline
                    .checked_duration_since(Instant::now())
                    .filter(|t| !t.is_zero())
                    .ok_or("RMA Read deadline expired")?;
                // SAFETY: the cursor validated the whole peer and emits disjoint
                // portions of its exclusive grant. Every window retains the lease.
                let ticket = unsafe {
                    engine.submit(
                        PreparedReads {
                            reads,
                            lease: Rc::clone(&self.lease),
                            attribution,
                            bytes,
                        },
                        timeout,
                    )
                }?;
                self.ordinal = end;
                self.tickets.push_back(PendingWindow {
                    ticket,
                    slot,
                    destinations,
                });
            } else if let Some(slot) = slot {
                available.push(slot);
            }
            if plan.exhausted() {
                self.plan = None;
                self.metadata = None;
            }
        }
        Ok(())
    }
    fn reads_complete(&self) -> bool {
        self.plan.is_none() && self.tickets.is_empty()
    }
}

/// Repeated requests to a peer run in order on the same owner. Their disjoint
/// output grants share registrations until the complete group has drained.
pub(super) fn call_group(
    peers: &mut [&mut Connection],
    requests: Vec<crate::transport::OutputRequest>,
    buffers: Option<&Arc<BufferPool>>,
    owner_id: u64,
    copies: &CopyExecutor,
) -> std::result::Result<(), ReadError> {
    if requests.is_empty() || requests.iter().any(|r| r.endpoint >= peers.len()) {
        return Err("RMA output group requires valid peers".to_string().into());
    }
    let mut budget = peers[0]
        .rma_budget
        .ok_or("missing RMA group budget".to_string())?;
    for credit in requests.iter().filter_map(|r| r.read_bytes) {
        budget.bytes = budget.bytes.min(credit.get());
    }
    let mut allocations: Vec<OutputAllocation> = vec![];
    let mut queued: Vec<VecDeque<_>> = (0..peers.len()).map(|_| VecDeque::new()).collect();
    for request in requests {
        for allocation in request.grant.registration_allocations()? {
            if !allocations.iter().any(|a| a.same_allocation(&allocation)) {
                allocations.push(allocation);
            }
        }
        queued[request.endpoint].push_back(request);
    }
    let mut targets = Targets::new(&peers[0].channel, allocations);
    let metadata = control_receive::MetadataBudget::new();
    let mut receiving = queued
        .iter_mut()
        .map(|queue| {
            queue
                .pop_front()
                .map(|request| {
                    request_descriptor(peers, request, buffers.map(Arc::as_ref), &metadata)
                })
                .transpose()
        })
        .collect::<Result<Vec<_>>>()?;
    // Fault only granted output ranges on the existing CPU pool, outside UCX's
    // registration cache lock. No DMA starts before all preparation tasks join.
    WriteGrant::prepare_pages(
        &mut receiving
            .iter_mut()
            .filter_map(|request| request.as_mut().map(|request| &mut request.grant))
            .chain(
                queued
                    .iter_mut()
                    .flat_map(|queue| queue.iter_mut().map(|request| &mut request.grant)),
            )
            .collect::<Vec<_>>(),
        copies,
    )?;
    // Remote preparation overlaps registration of the first usable target.
    targets.map(budget.bytes, buffers)?;
    let targets = Rc::new(targets);
    // These leases outlive the scope on success, failure and unwind. Copies
    // may still borrow an earlier request's scratch slot and output grant.
    let mut active = vec![];
    let mut completed = vec![];
    let mut copying = CopyCompletions {
        available: (0..targets.windows.len()).rev().collect(),
        pending: vec![],
    };
    copies.scope(|scope| -> std::result::Result<(), ReadError> {
        read_requests(
            peers,
            receiving,
            &mut queued,
            buffers.map(Arc::as_ref),
            &metadata,
            owner_id,
            &targets,
            budget,
            &mut active,
            &mut completed,
            &mut copying,
            copies,
            scope,
        )?;
        copying.poll()?;
        while !copying.pending.is_empty() {
            copying.wait()?;
        }
        Ok(())
    })??;
    let mut outputs = vec![];
    for peer in completed {
        let ReadLease {
            targets: registrations,
            keys: _,
            write,
        } = Rc::try_unwrap(peer.lease)
            .map_err(|_| "RMA window still retains write authority".to_string())?;
        drop(registrations);
        outputs.push(CompletedOutput {
            write,
            context: peer.context,
            bytes: peer.bytes,
            reads: peer.ordinal,
        });
    }
    let mut targets =
        Rc::try_unwrap(targets).map_err(|_| "RMA registration still retained".to_string())?;
    targets.unmap()?;
    drop(targets);
    for output in outputs {
        let _context = trace::enter(output.context);
        trace::record(
            "ucx.rma.completion",
            trace::now(),
            0,
            output.bytes as u64,
            0,
            [output.reads as u64, output.reads as u64, 0, 0],
        );
        // Every request is acknowledged and drained, and registrations are
        // released. A later request error instead drops all grants as failed.
        unsafe { output.write.complete() };
    }
    Ok(())
}

struct CompletedOutput {
    write: crate::output::RegisteredWrite,
    context: trace::Context,
    bytes: usize,
    reads: usize,
}

fn request_descriptor(
    peers: &mut [&mut Connection],
    request: crate::transport::OutputRequest,
    buffers: Option<&BufferPool>,
    metadata: &Rc<control_receive::MetadataBudget>,
) -> Result<PendingDescriptor> {
    let peer = &mut peers[request.endpoint];
    let _rpc = trace::enter(request.context);
    let _exchange = peer.exchange_context();
    peer.send_request(request.packet, buffers)?;
    Ok(PendingDescriptor {
        endpoint: request.endpoint,
        grant: request.grant,
        context: trace::context(),
        wait: trace::Span::new("ucx.rma.descriptor_wait", 0),
        receiver: control_receive::ResponseReceive::new(
            Arc::clone(&peer.channel),
            Rc::clone(metadata),
            peer.timeout,
        )?,
    })
}

fn read_requests<'scope>(
    peers: &mut [&mut Connection],
    mut receiving: Vec<Option<PendingDescriptor>>,
    queued: &mut [VecDeque<crate::transport::OutputRequest>],
    buffers: Option<&BufferPool>,
    metadata: &Rc<control_receive::MetadataBudget>,
    owner_id: u64,
    targets: &Rc<Targets>,
    budget: Budget,
    active: &mut Vec<PeerRead>,
    completed: &mut Vec<PeerRead>,
    copying: &mut CopyCompletions,
    copies: &'scope CopyExecutor,
    scope: &rayon::Scope<'scope>,
) -> std::result::Result<(), ReadError> {
    let count = receiving.iter().filter(|peer| peer.is_some()).count();
    let batches = count
        .checked_mul(PEER_WINDOWS)
        .ok_or("Read batch capacity overflow".to_string())?;
    let capacity = batches
        .checked_mul(budget.operations)
        .ok_or("Read plan capacity overflow".to_string())?;
    let mut owner_context = trace::namespaced_context();
    owner_context.0[4] = 0;
    owner_context.0[5] = u64::MAX;
    owner_context.0[6] = owner_id;
    owner_context.0[7] = trace::id();
    let _owner = trace::enter(owner_context);
    let mut remote_keys: Vec<Vec<Rc<RemoteKey>>> = vec![vec![]; peers.len()];
    let mut first_peer = 0;
    let mut engine = ReadEngine::new(Arc::clone(&peers[0].channel), budget, batches, capacity)?;
    let mut total = 0usize;
    let mut span = trace::Span::new("ucx.rma.group_readv", 0);
    let result = (|| -> std::result::Result<Stats, ReadError> {
        loop {
            engine.poll()?;
            copying.poll()?;
            // Return every completed slot before refilling in rotating order;
            // a large peer must not monopolize both shared receive windows.
            for peer in active.iter_mut() {
                peer.finish_ready(&mut engine, copying, copies, scope)?;
            }
            for offset in 0..active.len() {
                let index = (first_peer + offset) % active.len();
                active[index].advance(&mut engine, budget.operations, &mut copying.available)?;
            }
            first_peer = (first_peer + 1) % active.len().max(1);
            let mut ready = None;
            for (index, state) in receiving.iter_mut().enumerate() {
                if let Some(state) = state
                    && let Some(message) = state.receiver.poll()?
                {
                    ready = Some((index, message));
                    break;
                }
            }
            if let Some((index, message)) = ready {
                let PendingDescriptor {
                    endpoint,
                    grant,
                    context,
                    wait,
                    ..
                } = receiving[index].take().unwrap();
                wait.finish(0);
                let _context = trace::enter(context);
                let mut descriptor: Descriptor = match rmp_serde::from_slice(&message.bytes) {
                    Ok(value) => value,
                    Err(error) => {
                        if let Ok(Response {
                            error: Some(message),
                            ..
                        }) = rmp_serde::from_slice(&message.bytes)
                        {
                            return Err(ReadError::Response(message));
                        }
                        return Err(error.to_string().into());
                    }
                };
                let sizes = lengths(&descriptor)?;
                let bytes = sizes
                    .iter()
                    .try_fold(0usize, |n, &s| n.checked_add(s))
                    .ok_or("RMA peer byte overflow".to_string())?;
                let write = grant.prepare_registered(&mut descriptor.response, &sizes)?;
                let keys = descriptor
                    .regions
                    .iter()
                    .enumerate()
                    .map(|(index, region)| {
                        // Only the preceding descriptor set for this peer is
                        // cached. Changed addresses, extents or keys must unpack.
                        match remote_keys[endpoint].get(index) {
                            Some(key) if key.descriptor == *region => Ok(Rc::clone(key)),
                            _ => RemoteKey::new(&peers[endpoint].channel, region),
                        }
                    })
                    .collect::<Result<Vec<_>>>()?;
                remote_keys[endpoint].clone_from(&keys);
                let lease = Rc::new(ReadLease {
                    targets: Rc::clone(targets),
                    keys,
                    write,
                });
                let plan =
                    ReadPlan::new(descriptor, Rc::clone(&lease), (budget.bytes / count).max(1))?;
                total = total
                    .checked_add(bytes)
                    .ok_or("RMA group byte overflow".to_string())?;
                active.push(PeerRead {
                    endpoint,
                    context,
                    lease,
                    plan: Some(plan),
                    metadata: Some(message.retain_admission()),
                    tickets: VecDeque::new(),
                    deadline: Instant::now()
                        .checked_add(peers[endpoint].timeout)
                        .ok_or("Read deadline overflow".to_string())?,
                    bytes,
                    ordinal: 0,
                    completed_bytes: 0,
                    completed_reads: 0,
                });
            }
            let mut index = 0;
            while index < active.len() {
                if !active[index].reads_complete() {
                    index += 1;
                    continue;
                }
                // Only this peer's DMA must drain before ACK. Its CPU copies
                // retain their own slots; other peers keep the shared Read budget.
                let peer = &mut active[index];
                if peer.completed_bytes != peer.bytes || peer.completed_reads != peer.ordinal {
                    return Err("RMA peer completion ledger does not cover output"
                        .to_string()
                        .into());
                }
                let _context = trace::enter(peer.context);
                Rc::get_mut(&mut peer.lease)
                    .ok_or("RMA window still retains write authority".to_string())?
                    .keys
                    .clear();
                let acknowledge = trace::Span::new("ucx.rma.acknowledge", 0);
                peers[peer.endpoint].send_bytes(&[0xd3])?;
                acknowledge.finish(0);
                #[cfg(test)]
                group_tests::acknowledged_peer(peer.endpoint);
                let endpoint = peer.endpoint;
                completed.push(active.remove(index));
                if let Some(request) = queued[endpoint].pop_front() {
                    receiving[endpoint] =
                        Some(request_descriptor(peers, request, buffers, metadata)?);
                }
            }
            if active.is_empty() && receiving.iter().all(Option::is_none) {
                break;
            }
            // No native request can progress while every slot is copying.
            // Sleep on a CPU completion only after all descriptors/Reads drain.
            if copying.available.is_empty()
                && receiving.iter().all(Option::is_none)
                && active.iter().all(|peer| peer.tickets.is_empty())
                && !copying.pending.is_empty()
            {
                copying.wait()?;
            }
        }
        let stats = engine.stats()?;
        let mut reads = 0usize;
        for peer in completed.iter() {
            reads = reads
                .checked_add(peer.ordinal)
                .ok_or("Read count overflow".to_string())?;
        }
        if stats.bytes != total || stats.completed != reads || stats.submitted != reads {
            return Err("RMA group completion ledger does not cover output"
                .to_string()
                .into());
        }
        Ok(stats)
    })();
    #[cfg(test)]
    if result.is_err() {
        group_tests::read_failed();
    }
    span.set_bytes(total as u64);
    span.finish(if engine.status() < 0 {
        engine.status()
    } else {
        i32::from(result.is_err())
    });
    // This precedes any target, key or grant release, also on a late peer error.
    drop(engine);
    let stats = result?;
    let release_keys = trace::Span::new("ucx.rma.release_keys", 0);
    drop(remote_keys);
    release_keys.finish(0);
    #[cfg(test)]
    group_tests::record_completion(budget.bytes, stats.peak_bytes, stats.bytes);
    for peer in completed.iter() {
        let _context = trace::enter(peer.context);
        trace::record(
            "ucx.rma.group_member",
            trace::now(),
            0,
            peer.bytes as u64,
            0,
            [
                owner_context.0[6],
                owner_context.0[7],
                peer.ordinal as u64,
                0,
            ],
        );
    }
    trace::record(
        "ucx.rma.group_completion",
        trace::now(),
        0,
        stats.bytes as u64,
        0,
        [
            stats.submitted as u64,
            stats.completed as u64,
            stats.peak_operations as u64,
            stats.peak_bytes as u64,
        ],
    );
    Ok(())
}

impl Connection {
    pub(super) fn reply(
        &mut self,
        service: &Service,
        packet: Vec<Frame>,
        buffers: &BufferPool,
    ) -> Result<()> {
        let request_metrics = service.request_metrics(&packet);
        let prepare = trace::Span::new("server.prepare", 0);
        let response = service.prepare_transport_frames(packet, self.channel.1);
        prepare.finish(i32::from(response.is_err()));
        let response = match response {
            Ok(PreparedReply::Read { request, columns })
                if self.channel.1 && request.op == "get_rma_begin" =>
            {
                let session = self.read_snapshots.get_or_insert_with(|| {
                    crate::read_snapshot::Session::new(Arc::clone(&service.read_snapshots))
                });
                session.begin(request, columns).map(PreparedReply::Packet)
            }
            Ok(PreparedReply::Read { request, columns })
                if self.channel.1 && request.op == "get_rma" =>
            {
                let result = self.send_export(&request, &columns.iter().collect::<Vec<_>>(), None);
                request_metrics.finish(&result);
                return result;
            }
            Ok(PreparedReply::Snapshot { request, snapshot }) if self.channel.1 => {
                let result = snapshot.select(&request).and_then(|columns| {
                    self.send_export(&request, &columns, Some(&snapshot.registrations))
                });
                request_metrics.finish(&result);
                return result;
            }
            other => other,
        };
        let packet = response.and_then(|reply| reply.into_frames(Some(buffers)));
        request_metrics.finish(&packet);
        let packet = packet.unwrap_or_else(protocol::error);
        let result = self.send_frames(&packet);
        for frame in packet.into_iter().skip(1) {
            frame.recycle(buffers);
        }
        result
    }

    fn send_export(
        &mut self,
        request: &Request,
        columns: &[&ColumnReadLease],
        registrations: Option<&crate::read_snapshot::RegistrationRanges>,
    ) -> Result<()> {
        let sliced;
        let columns = if let Some(rows) = &request.read_rows {
            sliced = columns
                .iter()
                .map(|column| column.slice(rows.clone()))
                .collect::<Result<Vec<_>>>()?;
            sliced.iter().collect::<Vec<_>>()
        } else {
            columns.to_vec()
        };
        let total = columns
            .iter()
            .try_fold(0usize, |n, column| n.checked_add(column.payload_bytes))
            .ok_or("source byte overflow")?;
        // Immutable storage leases already retain the source through ACK.
        // Copy only if those ranges cannot be registered, before publishing
        // any descriptor; the fallback keeps its original cache reservation.
        let exported = export(&self.channel, request, &columns, registrations).or_else(|error| {
            self.prepare_payload_window(total, 1)?;
            if total == 0
                || self
                    .payload_window
                    .as_ref()
                    .is_none_or(|w| w.capacity() < total)
            {
                return Err(error);
            }
            trace::record(
                "ucx.rma.source_fallback",
                trace::now(),
                0,
                total as u64,
                1,
                [0; 4],
            );
            export_window(
                &self.channel,
                request,
                &columns,
                self.payload_window.take().unwrap(),
            )
        });
        let (mut lease, descriptor) = match exported {
            Ok(value) => value,
            Err(error) => return self.send_frames(&protocol::error(error)),
        };
        let header = rmp_serde::to_vec_named(&descriptor).map_err(|e| e.to_string())?;
        let packet = vec![Frame::Owned(header)];
        protocol::validate_packet(&packet)?;
        lease.published = true;
        self.send_frames(&packet)?;
        let mut ack = [0u8];
        let wait = trace::Span::new("ucx.rma.await_done", 0);
        check(self.receive_bytes(&mut ack, self.timeout))
            .map_err(|error| format!("RMA completion acknowledgement failed: {error}"))?;
        if ack != [0xd3] {
            return Err("invalid RMA completion acknowledgement".into());
        }
        wait.finish(0);
        lease.published = false;
        // ACK drains every remote read before this connection can overwrite
        // its window. Errors keep the lease private and close the endpoint.
        if let Some(window) = lease.window.take() {
            self.payload_window = Some(window);
        }
        Ok(())
    }

    pub(super) fn call_rma(
        &mut self,
        packet: Vec<Frame>,
        buffers: Option<&Arc<BufferPool>>,
        grant: WriteGrant,
        copies: &CopyExecutor,
    ) -> std::result::Result<(), ReadError> {
        let request = crate::transport::OutputRequest {
            endpoint: 0,
            packet,
            grant,
            context: trace::context(),
            read_bytes: None,
        };
        let owner_id = self.trace_id;
        call_group(&mut [self], vec![request], buffers, owner_id, copies)
    }
}
