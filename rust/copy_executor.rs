// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

//! A client-owned CPU pool. Scoped work completes before borrowed input returns.
#[cfg(any(feature = "ucx", test))]
#[path = "page_copy.rs"]
pub(crate) mod page_copy;

use crate::{Result, copy_observation, trace};
use rayon::{ThreadPool, prelude::*};
#[cfg(any(feature = "ucx", test))]
use std::sync::{Arc, atomic::AtomicBool};
use std::{
    mem::MaybeUninit,
    sync::{
        Mutex, OnceLock,
        atomic::{AtomicUsize, Ordering},
    },
};

// Scheduling hint only: no permits, admission limit, or payload ownership.
// Keep spare work for Rayon stealing as overlapping copy calls come and go.
const TASKS_PER_WORKER: usize = 8;

/// Copy into a private output whose pages may still need backing. On Linux,
/// the kernel can fault and copy pages in one call; denied or partial calls
/// fall back to the ordinary complete copy before any bytes are published.
pub(crate) fn copy_cold(source: &[u8], target: &mut [MaybeUninit<u8>]) {
    copy_scatter(&mut [(source, target)], true);
}

fn copy_iov_limit() -> usize {
    #[cfg(target_os = "linux")]
    {
        static IOV_LIMIT: OnceLock<usize> = OnceLock::new();
        *IOV_LIMIT.get_or_init(|| {
            usize::try_from(unsafe { libc::sysconf(libc::_SC_IOV_MAX) })
                .unwrap_or(16)
                .max(1)
        })
    }
    #[cfg(not(target_os = "linux"))]
    {
        1
    }
}

#[cfg(target_os = "linux")]
fn copy_source_memory(parts: &mut [(&[u8], &mut [MaybeUninit<u8>])]) -> bool {
    use std::{fs::File, os::fd::AsRawFd};
    static MEMORY: OnceLock<Option<(u32, File)>> = OnceLock::new();
    let Some((pid, memory)) = MEMORY.get_or_init(|| {
        File::open("/proc/self/mem")
            .ok()
            .map(|file| (std::process::id(), file))
    }) else {
        return false;
    };
    // The descriptor belongs to the address space that opened it. A child
    // must never read the parent's pages through an inherited descriptor.
    if *pid != std::process::id() {
        return false;
    }
    let span = trace::Span::new(
        "copy.source_memory_read",
        parts.iter().map(|(source, _)| source.len() as u64).sum(),
    );
    let complete = parts.iter_mut().all(|(source, target)| {
        assert_eq!(source.len(), target.len());
        let Ok(offset) = libc::off_t::try_from(source.as_ptr() as usize) else {
            return false;
        };
        // SAFETY: this is our live source borrow and an equally sized exclusive
        // destination. Partial writes stay private until the fallback overwrites them.
        let copied = unsafe {
            libc::pread(
                memory.as_raw_fd(),
                target.as_mut_ptr().cast(),
                source.len(),
                offset,
            )
        };
        copied >= 0 && copied as usize == source.len()
    });
    span.finish(i32::from(!complete));
    complete
}

fn copy_scatter(parts: &mut [(&[u8], &mut [MaybeUninit<u8>])], cold_output: bool) {
    #[cfg(not(target_os = "linux"))]
    let _ = cold_output;
    assert!(
        parts
            .iter()
            .all(|(source, target)| source.len() == target.len())
    );
    for parts in parts.chunks_mut(copy_iov_limit()) {
        #[cfg(target_os = "linux")]
        {
            let bytes = parts.iter().map(|(source, _)| source.len()).sum::<usize>();
            if bytes >= 64 * 1024 {
                // The proc reader avoids NUMA hint faults on borrowed sources,
                // but copies through a kernel page. Amortize its per-range calls.
                if !cold_output && bytes / parts.len() >= 64 * 1024 && copy_source_memory(parts) {
                    continue;
                }
                let sources: Vec<_> = parts
                    .iter()
                    .map(|(source, _)| libc::iovec {
                        iov_base: source.as_ptr().cast_mut().cast(),
                        iov_len: source.len(),
                    })
                    .collect();
                let targets: Vec<_> = parts
                    .iter_mut()
                    .map(|(_, target)| libc::iovec {
                        iov_base: target.as_mut_ptr().cast(),
                        iov_len: target.len(),
                    })
                    .collect();
                // Prepare missing destinations on first use; reused buffers
                // instead gather source pages through the kernel's read path.
                let stage = if cold_output {
                    "copy.page_copy"
                } else {
                    "copy.page_read"
                };
                let span = trace::Span::new(stage, bytes as u64);
                // SAFETY: matched lengths and exclusive, disjoint output slices.
                // All borrows remain live until this synchronous self-copy ends.
                let copied = unsafe {
                    if cold_output {
                        libc::process_vm_writev(
                            libc::getpid(),
                            sources.as_ptr(),
                            sources.len() as _,
                            targets.as_ptr(),
                            targets.len() as _,
                            0,
                        )
                    } else {
                        libc::process_vm_readv(
                            libc::getpid(),
                            targets.as_ptr(),
                            targets.len() as _,
                            sources.as_ptr(),
                            sources.len() as _,
                            0,
                        )
                    }
                };
                let complete = copied >= 0 && copied as usize == bytes;
                span.finish(i32::from(!complete));
                if complete {
                    continue;
                }
            }
        }
        for (source, target) in parts {
            // SAFETY: partial kernel writes remain private and may be overwritten.
            // The equal, disjoint slices stay borrowed until all bytes are written.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    source.as_ptr(),
                    target.as_mut_ptr().cast(),
                    source.len(),
                )
            };
        }
    }
}

fn copy_planned_ranges(
    ranges: &mut [(&mut [MaybeUninit<u8>], usize, &CopyPlan<'_>)],
    cold_output: bool,
) {
    let mut parts = Vec::new();
    let limit = copy_iov_limit();
    for (destination, start, plan) in ranges {
        let mut offset = *start;
        let mut remaining = &mut destination[..];
        while !remaining.is_empty() {
            let source = plan.first_piece(offset, remaining.len());
            let (target, rest) = remaining.split_at_mut(source.len());
            #[cfg(any(feature = "ucx", test))]
            let filled = plan
                .page_fill
                .is_some_and(|pages| pages.try_copy(source, target));
            #[cfg(not(any(feature = "ucx", test)))]
            let filled = false;
            #[cfg(all(test, target_arch = "aarch64"))]
            let filled = if plan.kernel != kernels::Kernel::Standard {
                kernels::copy(source, target, plan.kernel);
                true
            } else {
                filled
            };
            if !filled {
                parts.push((source, target));
            }
            if parts.len() == limit {
                copy_scatter(&mut parts, cold_output);
                parts.clear();
            }
            offset += source.len();
            remaining = rest;
        }
    }
    if !parts.is_empty() {
        copy_scatter(&mut parts, cold_output);
    }
}

type CopyRanges<'a, P> = Vec<(&'a mut [MaybeUninit<u8>], usize, P)>;

fn split_copy_tasks<P: Copy>(
    destinations: CopyRanges<'_, P>,
    width: usize,
    alignment: Option<usize>,
    pieces: u64,
) -> Vec<(CopyRanges<'_, P>, usize)> {
    let total = destinations
        .iter()
        .map(|(out, _, _)| out.len())
        .sum::<usize>();
    let planning = copy_observation::enabled().then(|| trace::Span::new("copy.plan", total as u64));
    let ranges = destinations.len();
    let mut tasks = vec![];
    let mut batch = vec![];
    let mut used = 0usize;
    for (destination, mut start, plan) in destinations {
        let mut destination = destination;
        while !destination.is_empty() {
            let length = copy_fragment(
                destination.as_ptr() as usize,
                destination.len(),
                width - used,
                alignment,
            );
            let (part, rest) = destination.split_at_mut(length);
            batch.push((part, start, plan));
            start += length;
            used += length;
            destination = rest;
            if used >= width || !destination.is_empty() {
                tasks.push((std::mem::take(&mut batch), used));
                used = 0;
            }
        }
    }
    if !batch.is_empty() {
        tasks.push((batch, used));
    }
    if let Some(planning) = planning {
        planning.finish(0);
        trace::record(
            "copy.plan_shape",
            trace::now(),
            0,
            total as u64,
            0,
            [tasks.len() as u64, ranges as u64, pieces, width as u64],
        );
        trace::record(
            "copy.plan_alignment",
            trace::now(),
            0,
            0,
            0,
            [alignment.unwrap_or(0) as u64, 0, 0, 0],
        );
    }
    tasks
}

fn execute_copy_task(
    batch: CopyRanges<'_, &CopyPlan<'_>>,
    task_bytes: usize,
    ready: u64,
    sample: bool,
    cold_output: bool,
    stage: &'static str,
) {
    let observing = copy_observation::enabled();
    let _task_context = trace::enter(batch[0].2.context);
    let id = if observing { trace::id() } else { 0 };
    copy_observation::ready_wait("copy.task_ready_wait", ready, id, task_bytes, batch.len());
    let mut sample = sample;
    let mut tasks = batch.into_iter().peekable();
    while let Some((destination, start, plan)) = tasks.next() {
        let context = plan.context;
        let _context = trace::enter(context);
        let mut bytes = destination.len();
        let source = sample.then(|| plan.first_piece(start, destination.len()));
        if let Some(source) = source {
            copy_observation::pages(id, false, source, &destination[..source.len()]);
        }
        let mut span = trace::Span::new(stage, 0);
        let mut ranges = vec![(destination, start, plan)];
        while tasks
            .peek()
            .is_some_and(|(_, _, plan)| plan.context == context)
        {
            let (destination, start, plan) = tasks.next().unwrap();
            bytes += destination.len();
            ranges.push((destination, start, plan));
        }
        copy_planned_ranges(&mut ranges, cold_output);
        span.set_bytes(bytes as u64);
        drop(span);
        if let Some(source) = source {
            copy_observation::pages(id, true, source, &ranges[0].0[..source.len()]);
        }
        sample = false;
    }
}

struct CopyActivity<'a>(&'a AtomicUsize);

impl<'a> CopyActivity<'a> {
    fn enter(active: &'a AtomicUsize) -> (Self, usize) {
        let count = active.fetch_add(1, Ordering::Relaxed) + 1;
        (Self(active), count)
    }
}

impl Drop for CopyActivity<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

fn task_width(total: usize, workers: usize, active: usize) -> usize {
    let tasks = (workers * TASKS_PER_WORKER).div_ceil(active).max(1);
    total.div_ceil(tasks).max(1)
}

fn page_table_span() -> Option<usize> {
    #[cfg(target_os = "linux")]
    {
        static SPAN: OnceLock<Option<usize>> = OnceLock::new();
        *SPAN.get_or_init(|| {
            // This is a task boundary hint, independent of whether huge pages
            // are enabled. The kernel reports the range covered below a PMD.
            let size =
                std::fs::read_to_string("/sys/kernel/mm/transparent_hugepage/hpage_pmd_size")
                    .ok()?
                    .trim()
                    .parse::<usize>()
                    .ok()?;
            (size > 1 && size.is_power_of_two()).then_some(size)
        })
    }
    #[cfg(not(target_os = "linux"))]
    None
}

fn copy_fragment(address: usize, length: usize, budget: usize, alignment: Option<usize>) -> usize {
    let count = length.min(budget);
    let Some(alignment) = alignment.filter(|_| count < length) else {
        return count;
    };
    let boundary = (address + count) & !(alignment - 1);
    if boundary > address {
        boundary - address
    } else {
        // Finish this page-table span even if an earlier short range consumed
        // most of the task's scheduling quota. Payload admission is unchanged.
        length.min(alignment - address % alignment)
    }
}

/// A logical byte stream assembled from borrowed, already validated row slices.
/// Tasks may cross row boundaries; no source borrow outlives the pool call.
pub struct CopyPlan<'a> {
    pieces: Vec<&'a [u8]>,
    offsets: Vec<usize>,
    context: trace::Context,
    #[cfg(any(feature = "ucx", test))]
    page_fill: Option<&'a page_copy::PageFill>,
    #[cfg(all(test, target_arch = "aarch64"))]
    pub(crate) kernel: kernels::Kernel,
}

impl<'a> CopyPlan<'a> {
    pub fn new(pieces: Vec<&'a [u8]>) -> Result<Self> {
        let mut offsets = vec![0usize];
        for piece in &pieces {
            offsets.push(
                offsets
                    .last()
                    .unwrap()
                    .checked_add(piece.len())
                    .ok_or("copy size overflow")?,
            );
        }
        Ok(Self {
            pieces,
            offsets,
            context: trace::context(),
            #[cfg(any(feature = "ucx", test))]
            page_fill: None,
            #[cfg(all(test, target_arch = "aarch64"))]
            kernel: kernels::Kernel::Standard,
        })
    }

    pub fn len(&self) -> usize {
        *self.offsets.last().unwrap()
    }

    pub fn pieces(&self) -> &[&'a [u8]] {
        &self.pieces
    }

    /// Select logical byte ranges without materializing an intermediate frame.
    /// Ranges may cross pieces, repeat or reorder bytes; empty ranges are valid.
    /// The returned plan borrows the original owners, not this plan's metadata.
    pub fn select(&self, ranges: impl IntoIterator<Item = std::ops::Range<usize>>) -> Result<Self> {
        let mut pieces = Vec::new();
        for range in ranges {
            if range.start > range.end || range.end > self.len() {
                return Err("copy source range out of bounds".into());
            }
            if range.is_empty() {
                continue;
            }
            let mut index = self
                .offsets
                .partition_point(|&offset| offset <= range.start)
                - 1;
            let mut start = range.start;
            while start < range.end {
                let end = range.end.min(self.offsets[index + 1]);
                if start < end {
                    pieces.push(
                        &self.pieces[index][start - self.offsets[index]..end - self.offsets[index]],
                    );
                }
                start = end;
                index += 1;
            }
        }
        Self::new(pieces)
    }

    fn first_piece(&self, start: usize, maximum: usize) -> &[u8] {
        let row = self.offsets.partition_point(|&offset| offset <= start) - 1;
        let offset = start - self.offsets[row];
        let piece = &self.pieces[row][offset..];
        &piece[..maximum.min(piece.len())]
    }
}

#[cfg(any(feature = "ucx", test))]
struct ScatterCompletion<'a, F: FnOnce(Result<()>)> {
    failed: AtomicBool,
    finish: Mutex<F>,
    activity: CopyActivity<'a>,
    context: trace::Context,
    started: u64,
    bytes: usize,
}

#[cfg(any(feature = "ucx", test))]
impl<F: FnOnce(Result<()>)> ScatterCompletion<'_, F> {
    fn finish(self: Arc<Self>) {
        // Every task releases its payload borrows before arriving here. Taking
        // the last owner reports completion once, without joining other work.
        let Some(state) = Arc::into_inner(self) else {
            return;
        };
        let failed = state.failed.into_inner();
        if state.started != 0 {
            let _context = trace::enter(state.context);
            trace::record(
                "copy.scatter_execute",
                state.started,
                trace::now() - state.started,
                state.bytes as u64,
                i32::from(failed),
                [0; 4],
            );
        }
        let result = if failed {
            Err("RMA output copy panicked".into())
        } else {
            Ok(())
        };
        drop(state.activity);
        state.finish.into_inner().unwrap()(result);
    }
}

pub struct CopyExecutor {
    limit: usize,
    active: AtomicUsize,
    // Diagnostic replay only; absent from the product layout and API.
    #[cfg(test)]
    probe: performance::Settings,
    pool: OnceLock<ThreadPool>,
    initialize: Mutex<()>,
    pid: u32,
    sampling: copy_observation::Sampling,
}

impl CopyExecutor {
    pub fn new(limit: usize) -> Result<Self> {
        if !(1..=64).contains(&limit) {
            return Err("copy_concurrency must be in 1..64".into());
        }
        Ok(Self {
            limit,
            active: AtomicUsize::new(0),
            #[cfg(test)]
            probe: Default::default(),
            pool: OnceLock::new(),
            initialize: Mutex::new(()),
            pid: std::process::id(),
            sampling: Default::default(),
        })
    }

    pub fn limit(&self) -> usize {
        self.limit
    }

    /// Reclaim owned interior pages before the allocator releases the address.
    /// The existing pool joins every discard here; no work or memory is deferred.
    pub(crate) fn discard_pages(&self, bytes: &mut [MaybeUninit<u8>]) {
        #[cfg(target_os = "linux")]
        {
            // Amortize pool handoff and VM syscalls over large allocations.
            if bytes.len() < 1024 * 1024 || self.pid != std::process::id() {
                return;
            }
            let Some(pool) = self.pool.get() else {
                return;
            };
            let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
            if page <= 0 {
                return;
            }
            let page = page as usize;
            let edge = (page - bytes.as_ptr() as usize % page) % page;
            let length = bytes.len().saturating_sub(edge) / page * page;
            if length == 0 {
                return;
            }
            let interior = &mut bytes[edge..edge + length];
            let span = trace::Span::new("output.discard_pages", length as u64);
            let context = trace::context();
            // One allocation needs one VM operation. Parallel subranges can
            // contend on the same kernel mapping lock without freeing sooner.
            let status = pool.install(|| {
                let _context = trace::enter(context);
                let worker = trace::Span::new("output.discard_worker", length as u64);
                // SAFETY: these whole pages lie inside an exclusively owned
                // allocation with no live DMA, registration owners or user aliases.
                // Edge pages may contain allocator metadata and remain untouched.
                let status = unsafe {
                    libc::madvise(interior.as_mut_ptr().cast(), length, libc::MADV_DONTNEED)
                };
                worker.finish(status);
                status
            });
            // A failed hint is harmless: the normal allocator release follows.
            span.finish(status);
        }
        #[cfg(not(target_os = "linux"))]
        let _ = bytes;
    }

    /// Scatter a completed, immutable receive window into exclusive output
    /// slices. Reuse the byte-balanced planner, independently of wire size.
    /// Only slice metadata is allocated; all nested work finishes before the
    /// caller may release its receive-window lease.
    #[cfg(any(feature = "ucx", test))]
    pub(crate) fn scatter(
        &self,
        source: &[u8],
        destinations: Vec<&mut [MaybeUninit<u8>]>,
        pages: Option<&page_copy::PageFill>,
        stage: &'static str,
    ) -> Result<()> {
        let total = destinations
            .iter()
            .try_fold(0usize, |sum, out| sum.checked_add(out.len()))
            .ok_or("scatter size overflow")?;
        if total != source.len() {
            return Err("scatter source and destination lengths differ".into());
        }
        let mut plan = CopyPlan::new(vec![source])?;
        plan.page_fill = pages;
        let mut offset = 0;
        let ranges = destinations
            .into_iter()
            .map(|out| {
                let start = offset;
                offset += out.len();
                (out, start, &plan)
            })
            .collect();
        self.copy_ranges(ranges, true, stage)
    }

    /// Enqueue leaf copies without a worker joining other pool work. The owner
    /// may consume completion after this call returns; every source/output borrow
    /// ends before notification, and the outer scope drains errors and panics.
    #[cfg(any(feature = "ucx", test))]
    pub(crate) fn scatter_scoped<'scope>(
        &'scope self,
        scope: &rayon::Scope<'scope>,
        source: &'scope [u8],
        destinations: Vec<&'scope mut [MaybeUninit<u8>]>,
        pages: Option<&'scope page_copy::PageFill>,
        finish: impl FnOnce(Result<()>) + Send + 'scope,
    ) {
        let total = destinations
            .iter()
            .try_fold(0usize, |sum, out| sum.checked_add(out.len()));
        if total != Some(source.len()) {
            finish(Err("scatter source and destination lengths differ".into()));
            return;
        }
        let total = source.len();
        let (activity, active) = CopyActivity::enter(&self.active);
        let width = task_width(total, self.limit(), active);
        let mut plan = CopyPlan::new(vec![source]).unwrap();
        plan.page_fill = pages;
        let plan = Arc::new(plan);
        let mut offset = 0;
        let pieces = destinations.len() as u64;
        let ranges = destinations
            .into_iter()
            .map(|out| {
                let start = offset;
                offset += out.len();
                (out, start, ())
            })
            .collect();
        let tasks = split_copy_tasks(ranges, width, page_table_span(), pieces);
        let sampled = self.sampling.task(tasks.len());
        let ready = if copy_observation::enabled() {
            trace::now()
        } else {
            0
        };
        let completion = Arc::new(ScatterCompletion {
            failed: AtomicBool::new(false),
            finish: Mutex::new(finish),
            activity,
            context: trace::context(),
            started: ready,
            bytes: total,
        });
        for (index, (batch, bytes)) in tasks.into_iter().enumerate() {
            let plan = Arc::clone(&plan);
            let completion = Arc::clone(&completion);
            scope.spawn(move |_| {
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let batch = batch
                        .into_iter()
                        .map(|(out, start, ())| (out, start, plan.as_ref()))
                        .collect();
                    execute_copy_task(
                        batch,
                        bytes,
                        ready,
                        sampled == Some(index),
                        true,
                        "output.copy_worker",
                    );
                }));
                if result.is_err() {
                    completion.failed.store(true, Ordering::Relaxed);
                }
                // The final plan reference must end before the last completion
                // can release this window for new DMA writes.
                drop(plan);
                completion.finish();
            });
        }
        drop(plan);
        completion.finish();
    }

    pub fn copy(
        &self,
        destinations: Vec<&mut [MaybeUninit<u8>]>,
        plans: &[CopyPlan<'_>],
        stage: &'static str,
    ) -> Result<()> {
        if destinations.len() != plans.len()
            || destinations
                .iter()
                .zip(plans)
                .any(|(out, plan)| out.len() != plan.len())
        {
            return Err("copy plan and destination lengths differ".into());
        }
        self.copy_ranges(
            destinations
                .into_iter()
                .zip(plans)
                .map(|(out, plan)| (out, 0, plan))
                .collect(),
            false,
            stage,
        )
    }

    fn copy_ranges(
        &self,
        destinations: Vec<(&mut [MaybeUninit<u8>], usize, &CopyPlan<'_>)>,
        cold_output: bool,
        stage: &'static str,
    ) -> Result<()> {
        #[cfg(all(test, target_arch = "aarch64"))]
        let cold_output = cold_output
            && destinations
                .iter()
                .all(|(_, _, plan)| plan.kernel == kernels::Kernel::Standard);
        let total = destinations
            .iter()
            .try_fold(0usize, |sum, (out, _, _)| sum.checked_add(out.len()))
            .ok_or("copy size overflow")?;
        let (_activity, active) = CopyActivity::enter(&self.active);
        let width = task_width(total, self.limit(), active);
        #[cfg(test)]
        let (width, _probe_activity) = self.probe.plan(width, total, self.limit());
        // Keep splits inside a contiguous cold range on page-span boundaries,
        // even when its scheduling quota is smaller. Tasks remain stealable.
        let alignment = cold_output.then(page_table_span).flatten();
        let observing = copy_observation::enabled();
        let pieces = destinations
            .iter()
            .map(|(_, _, p)| p.pieces.len() as u64)
            .sum();
        let tasks = split_copy_tasks(destinations, width, alignment, pieces);
        let sampled_task = self.sampling.task(tasks.len());
        let ready = if observing { trace::now() } else { 0 };
        // Caller-thread wall/CPU around the synchronous pool handoff and join.
        // Includes pool initialization, task work and observation when enabled;
        // it is not a measurement of scheduler delay or memcpy alone.
        let _execution = observing.then(|| trace::Span::new("copy.execute", total as u64));
        // Task width depends on bytes and overlapping calls, not peers or fields. Rayon
        // shares these tasks across this client's fixed pool, including a large
        // single field or one endpoint. Split mutable slices prove disjointness.
        self.run(|| {
            tasks.into_par_iter().with_max_len(1).enumerate().for_each(
                |(index, (batch, task_bytes))| {
                    execute_copy_task(
                        batch,
                        task_bytes,
                        ready,
                        sampled_task == Some(index),
                        cold_output,
                        stage,
                    );
                },
            )
        })
    }

    pub fn copy_owned(
        &self,
        destinations: &mut [Vec<u8>],
        plans: &[CopyPlan<'_>],
        stage: &'static str,
    ) -> Result<()> {
        if destinations.len() != plans.len()
            || destinations
                .iter()
                .zip(plans)
                .any(|(out, p)| out.capacity() < p.len())
        {
            return Err("snapshot buffers must have sufficient capacity".into());
        }
        // Reused buffers retain their backing pages; their copy can gather
        // sources instead of preparing destination pages again.
        let cold_output = destinations
            .iter()
            .zip(plans)
            .any(|(out, plan)| out.len() < plan.len());
        let slices = destinations
            .iter_mut()
            .zip(plans)
            .map(|(out, plan)| {
                out.clear();
                (&mut out.spare_capacity_mut()[..plan.len()], 0, plan)
            })
            .collect();
        self.copy_ranges(slices, cold_output, stage)?;
        for (out, plan) in destinations.iter_mut().zip(plans) {
            // SAFETY: every byte was initialized above; borrowed tasks are
            // drained before copy returns. Failure leaves Vec lengths at zero.
            unsafe {
                out.set_len(plan.len());
            }
        }
        Ok(())
    }

    pub fn run<T: Send>(&self, task: impl FnOnce() -> T + Send) -> Result<T> {
        Ok(self.ready_pool()?.install(task))
    }

    /// Keep the producer on its calling thread (e.g. the UCX owner). Only
    /// explicitly spawned, borrowed CPU work runs in our reusable pool. Every
    /// child is joined on success, error and unwind before returning.
    #[cfg(any(feature = "ucx", test))]
    pub fn scope<'scope, T>(&self, task: impl FnOnce(&rayon::Scope<'scope>) -> T) -> Result<T> {
        Ok(self.ready_pool()?.in_place_scope(task))
    }

    fn ready_pool(&self) -> Result<&ThreadPool> {
        // Initialization occurs on the caller before any network work. Racing
        // initializers must not create independent pools with separate budgets.
        // A failed build is returned rather than cached as a permanent failure.
        if self.pid != std::process::id() {
            return Err("copy executor cannot be used after fork".into());
        }
        if self.pool.get().is_none() {
            let preparing =
                copy_observation::enabled().then(|| trace::Span::new("copy.pool_ready", 0));
            let _guard = self
                .initialize
                .lock()
                .map_err(|_| "copy pool initialization failed")?;
            if self.pool.get().is_none() {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(self.limit)
                    .thread_name(|i| format!("tq-copy-{i}"))
                    .build()
                    .map_err(|e| format!("copy pool creation failed: {e}"))?;
                let _ = self.pool.set(pool);
            }
            if let Some(preparing) = preparing {
                preparing.finish(0);
            }
        }
        Ok(self.pool.get().unwrap())
    }
}

impl Drop for CopyExecutor {
    fn drop(&mut self) {
        // Parent workers do not exist in the child. Do not enter an inherited
        // Rayon registry; the child releases these process-local pages on exit.
        if self.pid != std::process::id()
            && let Some(pool) = self.pool.take()
        {
            std::mem::forget(pool);
        }
    }
}

#[cfg(test)]
mod performance {
    include!("../scripts/diagnostics/copy_probe.rs");
}

#[cfg(all(test, target_arch = "aarch64"))]
pub(crate) mod kernels {
    include!("../scripts/diagnostics/copy_kernels.rs");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_os = "linux")]
    #[test]
    fn source_memory_copies_live_ranges_without_touching_neighbors() {
        let mut source: Vec<u8> = (0..200_003).map(|i| (i % 251) as u8).collect();
        let mut outputs: [Vec<_>; 2] =
            std::array::from_fn(|_| vec![MaybeUninit::new(252u8); 70_003]);
        for _ in 0..3 {
            source
                .iter_mut()
                .for_each(|byte| *byte = byte.wrapping_add(1));
            let (left, right) = outputs.split_at_mut(1);
            let mut parts = [
                (&source[3..70_003], &mut left[0][1..70_001]),
                (&source[100_001..170_001], &mut right[0][2..70_002]),
            ];
            if !copy_source_memory(&mut parts) {
                eprintln!("proc memory reads unavailable; checking the complete fallback");
                copy_scatter(&mut parts, false);
            }
            for (expected, actual) in parts {
                assert!(
                    actual
                        .iter()
                        .zip(expected)
                        .all(|(byte, &expected)| { (unsafe { byte.assume_init() }) == expected })
                );
            }
            for (bytes, start) in outputs.iter().zip([1, 2]) {
                assert!(
                    bytes[..start]
                        .iter()
                        .chain(&bytes[start + 70_000..])
                        .all(|byte| unsafe { byte.assume_init() } == 252)
                );
            }
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn source_memory_never_uses_a_parent_descriptor_after_fork() {
        let source = [42u8];
        let mut target = [MaybeUninit::new(0u8)];
        // Initialize the cache before fork; the child takes only the PID guard
        // or unavailable-reader path, then exits without allocating or tracing.
        copy_source_memory(&mut [(&source, &mut target)]);
        let child = unsafe { libc::fork() };
        assert!(child >= 0);
        if child == 0 {
            let copied = copy_source_memory(&mut [(&source, &mut target)]);
            unsafe { libc::_exit(i32::from(copied)) };
        }
        let mut status = 0;
        assert_eq!(unsafe { libc::waitpid(child, &mut status, 0) }, child);
        assert!(libc::WIFEXITED(status));
        assert_eq!(libc::WEXITSTATUS(status), 0);
    }

    #[test]
    fn vectored_copies_preserve_unaligned_edges_and_repeated_writes() {
        for length in [0, 1, 65535, 65536, 65537, 1024 * 1024 + 13] {
            let mut source: Vec<u8> = (0..length + 7).map(|i| (i % 251) as u8).collect();
            let mut bytes = vec![MaybeUninit::new(252u8); length + 11];
            for cold_output in [true, false, true, false] {
                source
                    .iter_mut()
                    .for_each(|byte| *byte = byte.wrapping_add(1));
                copy_scatter(
                    &mut [(&source[7..], &mut bytes[3..3 + length])],
                    cold_output,
                );
                assert!(
                    bytes[..3]
                        .iter()
                        .all(|byte| unsafe { byte.assume_init() } == 252)
                );
                assert!(
                    bytes[3 + length..]
                        .iter()
                        .all(|byte| unsafe { byte.assume_init() } == 252)
                );
                assert!(
                    bytes[3..3 + length]
                        .iter()
                        .zip(&source[7..])
                        .all(|(byte, &expected)| unsafe { byte.assume_init() } == expected)
                );
            }
        }
    }

    #[test]
    fn cold_scatter_batches_many_ragged_rows_without_touching_neighbors() {
        let lengths: Vec<_> = (0..2201).map(|row| row % 139).collect();
        let source: Vec<u8> = (0..lengths.iter().sum()).map(|i| (i % 251) as u8).collect();
        for workers in [1, 3] {
            let copies = CopyExecutor::new(workers).unwrap();
            let mut outputs: Vec<_> = lengths
                .iter()
                .map(|&length| vec![MaybeUninit::new(253u8); length + 2])
                .collect();
            for _ in 0..2 {
                let targets = outputs
                    .iter_mut()
                    .zip(&lengths)
                    .map(|(bytes, &length)| &mut bytes[1..1 + length])
                    .collect();
                copies
                    .scatter(&source, targets, None, "test.cold_scatter")
                    .unwrap();
                let mut offset = 0;
                for (bytes, &length) in outputs.iter().zip(&lengths) {
                    assert_eq!(unsafe { bytes[0].assume_init() }, 253);
                    assert_eq!(unsafe { bytes[length + 1].assume_init() }, 253);
                    for (actual, &expected) in bytes[1..1 + length]
                        .iter()
                        .zip(&source[offset..offset + length])
                    {
                        assert_eq!(unsafe { actual.assume_init() }, expected);
                    }
                    offset += length;
                }
            }
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn discards_only_exclusive_interior_pages_and_joins_before_returning() {
        let copies = CopyExecutor::new(3).unwrap();
        copies.run(|| ()).unwrap();
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
        let mut bytes = vec![MaybeUninit::new(91u8); 4 * 1024 * 1024 + 2 * page];
        let first = page + 7;
        let last = bytes.len() - page - 5;
        let address = bytes.as_ptr() as usize;
        let start = first + (page - (address + first) % page) % page;
        let end = last - (address + last) % page;
        copies.discard_pages(&mut bytes[first..last]);
        for (index, byte) in bytes.into_iter().enumerate() {
            // Private anonymous pages become zero; only their bytes may change.
            assert_eq!(
                unsafe { byte.assume_init() },
                if (start..end).contains(&index) { 0 } else { 91 }
            );
        }
        let mut small = [MaybeUninit::new(17u8); 64];
        copies.discard_pages(&mut small);
        assert!(small.iter().all(|byte| unsafe { byte.assume_init() } == 17));
    }

    #[test]
    fn logical_ranges_cross_empty_pieces_and_preserve_repeated_order() {
        let plan = CopyPlan::new(vec![b"", b"ab", b"", b"cdef", b"", b"gh", b""]).unwrap();
        let selected = plan.select([3..8, 0..0, 0..3, 2..6, 8..8]).unwrap();
        let mut output = vec![Vec::with_capacity(selected.len())];
        CopyExecutor::new(4)
            .unwrap()
            .copy_owned(&mut output, &[selected], "test.copy")
            .unwrap();
        assert_eq!(output[0], b"defghabccdef");
        assert!(plan.select(std::iter::once(0..9)).is_err());
        assert!(plan.select([std::ops::Range { start: 3, end: 2 }]).is_err());
        assert_eq!(
            CopyPlan::new(vec![])
                .unwrap()
                .select(std::iter::once(0..0))
                .unwrap()
                .len(),
            0
        );
    }
    use std::{collections::HashSet, sync::Barrier};

    #[test]
    fn adaptive_split_preserves_low_load_supply_and_bounded_work() {
        for workers in [1, 2, 3, 8, 32, 64] {
            for total in [0usize, 1, 129, 8191, 8 * 1024 * 1024] {
                if total > workers {
                    assert!(total.div_ceil(task_width(total, workers, 1)) > workers);
                }
                let mut previous = 0;
                for active in 1..=256 {
                    let width = task_width(total, workers, active);
                    assert!(width >= previous);
                    assert!(total.div_ceil(width) <= workers * TASKS_PER_WORKER);
                    previous = width;
                }
            }
        }
    }

    #[test]
    fn cold_fragments_keep_boundaries_and_cover_unaligned_ranges() {
        for alignment in [64, 4096, 2 * 1024 * 1024] {
            for address in [0, 1, alignment - 1, alignment + 17] {
                for length in [1, alignment - 1, alignment, 3 * alignment + 7] {
                    for budget in [1, alignment / 2, alignment, alignment + 19] {
                        let mut offset = 0;
                        while offset < length {
                            let count = copy_fragment(
                                address + offset,
                                length - offset,
                                budget,
                                Some(alignment),
                            );
                            assert!(count > 0 && count <= length - offset);
                            assert!(count < budget + alignment);
                            offset += count;
                            if offset < length {
                                assert_eq!((address + offset) % alignment, 0);
                            }
                        }
                        assert_eq!(offset, length);
                        assert_eq!(
                            copy_fragment(address, length, budget, None),
                            length.min(budget)
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn activity_is_released_during_unwind_without_reserving_workers() {
        let executor = CopyExecutor::new(2).unwrap();
        let failed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            executor
                .scope(|scope| {
                    scope.spawn(|_| {
                        let (_guard, count) = CopyActivity::enter(&executor.active);
                        assert!(count > 0);
                        panic!("injected scoped failure");
                    });
                })
                .unwrap();
        }));
        assert!(failed.is_err());
        assert_eq!(executor.active.load(Ordering::Relaxed), 0);
        let plan = CopyPlan::new(vec![b"still usable"]).unwrap();
        let mut out = [Vec::with_capacity(plan.len())];
        executor.copy_owned(&mut out, &[plan], "test.copy").unwrap();
        assert_eq!(out[0], b"still usable");
        assert_eq!(executor.active.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn overlapping_ragged_copies_preserve_bytes_and_release_activity() {
        let executor = CopyExecutor::new(8).unwrap();
        let barrier = Barrier::new(16);
        std::thread::scope(|scope| {
            for producer in 0..16 {
                let executor = &executor;
                let barrier = &barrier;
                scope.spawn(move || {
                    let source: Vec<u8> = (0..128 * 1024 + producer * 127)
                        .map(|i| ((i + producer * 17) % 251) as u8)
                        .collect();
                    let (head, tail) = source.split_at(117);
                    let plans = [CopyPlan::new(vec![tail, &[], head]).unwrap()];
                    let expected: Vec<u8> = tail.iter().chain(head).copied().collect();
                    let mut output = [Vec::with_capacity(source.len())];
                    barrier.wait();
                    for _ in 0..4 {
                        output[0].clear();
                        executor
                            .copy_owned(&mut output, &plans, "test.copy")
                            .unwrap();
                        assert_eq!(output[0], expected);
                    }
                });
            }
        });
        assert_eq!(executor.active.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn scatters_windows_across_unaligned_rows_inside_existing_pool() {
        for (length, workers) in [1009, 16 * 1024 * 1024 + 1009]
            .into_iter()
            .flat_map(|length| [1, 2, 3, 8].map(|workers| (length, workers)))
        {
            let source: Vec<u8> = (0..length).map(|i| (i % 251) as u8).collect();
            let executor = CopyExecutor::new(workers).unwrap();
            let mut output = vec![MaybeUninit::new(0); source.len()];
            executor
                .scope(|scope| {
                    scope.spawn(|_| {
                        // Match a message crossing fields and rows, including an
                        // empty row, with reverse physical destination order.
                        let (left, right) = output.split_at_mut(129);
                        executor
                            .scatter(&source, vec![right, &mut [], left], None, "test.scatter")
                            .unwrap();
                    });
                })
                .unwrap();
            let actual: Vec<_> = output
                .into_iter()
                .map(|v| unsafe { v.assume_init() })
                .collect();
            assert_eq!(&actual[129..], &source[..length - 129]);
            assert_eq!(&actual[..129], &source[length - 129..]);
            executor
                .scatter(&[], vec![&mut []], None, "test.scatter")
                .unwrap();
        }
    }

    #[test]
    fn scatter_rejects_incomplete_or_excess_destinations_before_writing() {
        let executor = CopyExecutor::new(2).unwrap();
        for source in [&[9u8; 62][..], &[9u8; 64][..]] {
            let mut canary = [MaybeUninit::new(71); 63];
            assert!(
                executor
                    .scatter(source, vec![&mut canary], None, "test.scatter")
                    .is_err()
            );
            // SAFETY: initialized canary; rejection must leave it untouched.
            assert!(canary.iter().all(|v| unsafe { v.assume_init() == 71 }));
        }
    }

    #[test]
    fn scoped_scatter_completes_without_waiting_for_unrelated_pool_work() {
        use std::sync::mpsc;
        use std::time::Duration;
        let timeout = Duration::from_secs(10);
        for workers in [2, 3, 8] {
            let executor = CopyExecutor::new(workers).unwrap();
            let source: Vec<u8> = (0..4 * 1024 * 1024 + 37).map(|i| (i % 251) as u8).collect();
            let mut output = vec![MaybeUninit::new(0); source.len()];
            let (started, blocked) = mpsc::channel();
            let (release, resume) = mpsc::channel();
            let (done, finished) = mpsc::channel();
            executor
                .scope(|scope| {
                    scope.spawn(move |_| {
                        started.send(()).unwrap();
                        resume.recv_timeout(timeout).unwrap();
                    });
                    blocked.recv_timeout(timeout).unwrap();
                    let (left, right) = output.split_at_mut(131);
                    executor.scatter_scoped(
                        scope,
                        &source,
                        vec![right, &mut [], left],
                        None,
                        move |result| {
                            done.send(result).unwrap();
                        },
                    );
                    let result = finished.recv_timeout(timeout);
                    release.send(()).unwrap();
                    result.expect("window waited for unrelated work").unwrap();
                    assert!(finished.try_recv().is_err(), "window completed twice");
                })
                .unwrap();
            let actual: Vec<_> = output
                .into_iter()
                .map(|v| unsafe { v.assume_init() })
                .collect();
            assert_eq!(&actual[131..], &source[..source.len() - 131]);
            assert_eq!(&actual[..131], &source[source.len() - 131..]);
            assert_eq!(executor.active.load(Ordering::Relaxed), 0);
        }
    }

    #[test]
    fn scoped_scatter_drains_on_owner_error_and_handles_empty_or_invalid_input() {
        use std::sync::mpsc;
        let executor = CopyExecutor::new(1).unwrap();
        let source = vec![47u8; 128 * 1024 + 13];
        let mut output = vec![MaybeUninit::new(0); source.len()];
        let (done, finished) = mpsc::channel();
        let result = executor
            .scope(|scope| {
                executor.scatter_scoped(scope, &source, vec![&mut output], None, move |result| {
                    done.send(result).unwrap();
                });
                Err::<(), _>("owner failed")
            })
            .unwrap();
        assert_eq!(result, Err("owner failed"));
        finished.recv().unwrap().unwrap();
        assert!(output.iter().all(|v| unsafe { v.assume_init() == 47 }));
        for source in [&[][..], &[1u8][..]] {
            let (done, finished) = mpsc::channel();
            executor
                .scope(|scope| {
                    executor.scatter_scoped(scope, source, vec![&mut []], None, move |result| {
                        done.send(result).unwrap();
                    });
                })
                .unwrap();
            assert_eq!(finished.recv().unwrap().is_ok(), source.is_empty());
            assert!(finished.try_recv().is_err());
        }
        assert_eq!(executor.active.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn producer_scope_keeps_owner_thread_and_drains_borrowed_work_on_error() {
        let executor = CopyExecutor::new(2).unwrap();
        let caller = std::thread::current().id();
        let mut bytes = [0; 32];
        let result = executor
            .scope(|scope| {
                assert_eq!(std::thread::current().id(), caller);
                for destination in bytes.chunks_mut(8) {
                    scope.spawn(move |_| {
                        assert_ne!(std::thread::current().id(), caller);
                        destination.fill(37);
                    });
                }
                Err::<(), _>("receive failed")
            })
            .unwrap();
        assert_eq!(result, Err("receive failed"));
        assert_eq!(bytes, [37; 32]);
    }

    #[test]
    fn reuses_bounded_workers_for_scoped_borrows() {
        let executor = CopyExecutor::new(2).unwrap();
        let barrier = Barrier::new(2);
        let mut all = HashSet::new();
        for _ in 0..4 {
            let values = [17, 29];
            let ids: Vec<_> = executor
                .run(|| {
                    values
                        .par_iter()
                        .map(|value| {
                            assert!(*value == 17 || *value == 29);
                            barrier.wait();
                            std::thread::current().id()
                        })
                        .collect()
                })
                .unwrap();
            assert_ne!(ids[0], ids[1]);
            all.extend(ids);
        }
        assert_eq!(all.len(), 2);
    }

    #[test]
    fn copies_across_empty_and_variable_rows_with_one_large_column() {
        let source: Vec<u8> = (0..1009).map(|i| (i % 251) as u8).collect();
        let plans = [
            CopyPlan::new(vec![
                &[],
                &source[17..900],
                &[],
                &source[..17],
                &source[900..],
                &[],
            ])
            .unwrap(),
            CopyPlan::new(vec![&[], &[]]).unwrap(),
        ];
        let expected: Vec<_> = source[17..900]
            .iter()
            .chain(&source[..17])
            .chain(&source[900..])
            .copied()
            .collect();
        for workers in [1, 2, 3, 8, 64] {
            let executor = CopyExecutor::new(workers).unwrap();
            let mut out = [Vec::with_capacity(source.len() * 2), Vec::new()];
            executor.copy_owned(&mut out, &plans, "test.copy").unwrap();
            assert_eq!(out[0], expected);
            assert!(out[1].is_empty());
        }
    }

    #[test]
    fn rejects_mismatched_destinations_before_writing_or_publishing() {
        let executor = CopyExecutor::new(2).unwrap();
        let source = [9; 64];
        let plans = [CopyPlan::new(vec![&source]).unwrap()];
        let mut short = [Vec::with_capacity(8)];
        assert!(
            executor
                .copy_owned(&mut short, &plans, "test.copy")
                .is_err()
        );
        assert!(short[0].is_empty());
        let mut mismatched = [vec![31; 64], vec![17; 64]];
        assert!(
            executor
                .copy_owned(&mut mismatched, &plans, "test.copy")
                .is_err()
        );
        assert_eq!(mismatched, [vec![31; 64], vec![17; 64]]);
        let mut canary = [MaybeUninit::new(71); 63];
        assert!(
            executor
                .copy(vec![&mut canary], &plans, "test.copy")
                .is_err()
        );
        // SAFETY: the entire array was initialized and rejection writes nothing.
        assert!(
            canary
                .iter()
                .all(|value| unsafe { value.assume_init() == 71 })
        );
    }

    #[test]
    fn overwrites_cached_snapshots_and_initializes_unwritten_tails() {
        let executor = CopyExecutor::new(3).unwrap();
        let source: Vec<u8> = (0..6 * 1024 * 1024 + 7).map(|i| (i % 251) as u8).collect();
        let plan = CopyPlan::new(vec![&source[19..], &[], &source[..19]]).unwrap();
        let expected: Vec<_> = source[19..].iter().chain(&source[..19]).copied().collect();
        for initialized in [0, source.len() / 2, source.len(), source.len() + 13] {
            let mut target = Vec::with_capacity(source.len() + 13);
            target.resize(initialized, 255);
            let address = target.as_ptr();
            let mut outputs = [target];
            for _ in 0..2 {
                executor
                    .copy_owned(&mut outputs, std::slice::from_ref(&plan), "test.copy")
                    .unwrap();
                assert_eq!(outputs[0].as_ptr(), address);
                assert_eq!(outputs[0], expected);
            }
        }
    }
}
