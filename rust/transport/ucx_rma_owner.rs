// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

//! Owner-local Read states. Native borrows never outlive these owned resources.
use super::*;
use crate::output::RegisteredWrite;
use std::rc::Rc;

const IN_PROGRESS: c_int = 1; // UCS_INPROGRESS, stable UCX status ABI.

unsafe extern "C" {
    fn tq_ucx_read_engine_create(
        channel: *mut c_void,
        batches: usize,
        operations: usize,
        bytes: usize,
        reads: usize,
        progress: *mut ProgressTrace,
        engine: *mut *mut c_void,
    ) -> c_int;
    fn tq_ucx_read_begin(
        engine: *mut c_void,
        reads: *const Read,
        count: usize,
        timeout: f64,
        traces: *mut FrameTrace,
        batch: *mut *mut c_void,
    ) -> c_int;
    fn tq_ucx_read_poll(engine: *mut c_void) -> c_int;
    fn tq_ucx_read_result(batch: *mut c_void, stats: *mut Stats) -> c_int;
    fn tq_ucx_read_engine_stats(engine: *mut c_void, stats: *mut Stats) -> c_int;
    fn tq_ucx_read_release(batch: *mut c_void) -> c_int;
    fn tq_ucx_read_cancel(engine: *mut c_void) -> c_int;
    fn tq_ucx_read_engine_destroy(engine: *mut c_void);
}

// One validated peer's exclusive grant. Multiple windows retain the same lease;
// registrations shared with other peers remain on this serialized owner.
pub(super) struct ReadLease {
    pub targets: Rc<Targets>,
    pub keys: Vec<Rc<RemoteKey>>,
    pub write: RegisteredWrite,
}

pub(super) struct PreparedReads {
    pub reads: Vec<Read>,
    pub lease: Rc<ReadLease>,
    pub attribution: Vec<(trace::Context, usize)>,
    pub bytes: usize,
}

struct Submission {
    native: Option<NonNull<c_void>>,
    job: PreparedReads,
    diagnostic: TransferTrace,
}

#[derive(Clone)]
pub(super) struct Ticket {
    engine: Rc<()>,
    sequence: u64,
}

pub(super) struct Completed {
    pub job: PreparedReads,
    pub stats: Stats,
    diagnostic: TransferTrace,
}
impl Completed {
    pub fn emit(&self) {
        self.diagnostic.emit_rma_group(
            self.job.reads.iter().map(|r| r.length),
            &self.job.attribution,
            0,
        );
    }
}

// NonNull and Channel are deliberately !Send/!Sync. All progress, map/unmap,
// callbacks and destruction belong to the serialized I/O owner.
pub(super) struct ReadEngine {
    native: NonNull<c_void>,
    identity: Rc<()>,
    _channel: Arc<Channel>,
    submissions: BTreeMap<u64, Submission>,
    // Vec allocations remain stable when the engine moves. No native pointer
    // references an inline Rust field or a movable BTreeMap value.
    progress: Vec<ProgressTrace>,
    context: trace::Context,
    next_ticket: u64,
    read_count: usize,
    status: c_int,
}

impl ReadEngine {
    pub fn new(
        channel: Arc<Channel>,
        budget: Budget,
        batches: usize,
        reads: usize,
    ) -> Result<Self> {
        let mut progress = if trace::enabled() {
            vec![ProgressTrace::default()]
        } else {
            vec![]
        };
        let mut native = std::ptr::null_mut();
        let observation = if progress.is_empty() {
            std::ptr::null_mut()
        } else {
            progress.as_mut_ptr()
        };
        // SAFETY: channel and optional observation allocation move into this
        // guard and are retained until native destroy has drained all requests.
        check(unsafe {
            tq_ucx_read_engine_create(
                channel.as_ptr(),
                batches,
                budget.operations.min(reads.max(1)),
                budget.bytes,
                reads.max(1),
                observation,
                &mut native,
            )
        })?;
        Ok(Self {
            native: NonNull::new(native).ok_or("empty Read engine")?,
            identity: Rc::new(()),
            _channel: channel,
            submissions: BTreeMap::new(),
            progress,
            context: trace::context(),
            next_ticket: 0,
            read_count: 0,
            status: 0,
        })
    }

    /// # Safety
    /// Every Read must refer only to the registrations, remote keys and exclusive
    /// destinations retained in `job`. This window covers part of the lease;
    /// the caller must prove disjoint full coverage before publishing the grant.
    /// Native admission checks current ranges and cross-batch overlap, but
    /// cannot establish Rust ownership or detect already retired duplicate writes.
    pub unsafe fn submit(&mut self, job: PreparedReads, timeout: Duration) -> Result<Ticket> {
        if job.attribution.len() != job.reads.len() {
            return Err("Read attribution does not cover plan".into());
        }
        let ticket = self.next_ticket;
        let next = ticket.checked_add(1).ok_or("Read ticket overflow")?;
        let count = self
            .read_count
            .checked_add(job.reads.len())
            .ok_or("Read trace count overflow")?;
        let diagnostic = TransferTrace::new(job.reads.len());
        // Own all resources before C may retain their addresses. begin does not
        // post DMA; failed admission drops only this unsubmitted job.
        let submission = self.submissions.entry(ticket).or_insert(Submission {
            native: None,
            job,
            diagnostic,
        });
        let mut native = std::ptr::null_mut();
        let status = unsafe {
            tq_ucx_read_begin(
                self.native.as_ptr(),
                submission.job.reads.as_ptr(),
                submission.job.reads.len(),
                timeout.as_secs_f64(),
                submission.diagnostic.frames_ptr(),
                &mut native,
            )
        };
        if status != 0 {
            self.submissions.remove(&ticket);
            return Err(check(status).unwrap_err());
        }
        submission.native = Some(NonNull::new(native).ok_or("empty Read batch")?);
        self.next_ticket = next;
        self.read_count = count;
        Ok(Ticket {
            engine: Rc::clone(&self.identity),
            sequence: ticket,
        })
    }

    pub fn poll(&mut self) -> Result<bool> {
        // SAFETY: every native plan, key, region, grant and trace is still owned.
        self.status = unsafe { tq_ucx_read_poll(self.native.as_ptr()) };
        if self.status == IN_PROGRESS {
            Ok(false)
        } else {
            check(self.status).map(|()| true)
        }
    }

    #[cfg(test)]
    pub fn take(&mut self, ticket: &Ticket) -> Result<Completed> {
        self.take_ready(ticket)?
            .ok_or_else(|| "Read is still in progress".into())
    }

    pub fn take_ready(&mut self, ticket: &Ticket) -> Result<Option<Completed>> {
        if !Rc::ptr_eq(&ticket.engine, &self.identity) {
            return Err("Read ticket belongs to another engine".into());
        }
        let submission = self
            .submissions
            .get(&ticket.sequence)
            .ok_or("unknown or consumed Read ticket")?;
        let native = submission.native.ok_or("Read was not admitted")?;
        let mut stats = Stats::default();
        let status = unsafe { tq_ucx_read_result(native.as_ptr(), &mut stats) };
        if status == IN_PROGRESS {
            return Ok(None);
        }
        check(status)?;
        if stats.submitted != submission.job.reads.len()
            || stats.completed != submission.job.reads.len()
            || stats.bytes != submission.job.bytes
        {
            return Err("Read completion ledger does not cover output".into());
        }
        // Only release removes C's descriptor/trace borrows. The returned job
        // still owns unpublished output grants and registrations for final ACK.
        check(unsafe { tq_ucx_read_release(native.as_ptr()) })?;
        let submission = self.submissions.remove(&ticket.sequence).unwrap();
        Ok(Some(Completed {
            job: submission.job,
            stats,
            diagnostic: submission.diagnostic,
        }))
    }

    pub fn stats(&self) -> Result<Stats> {
        let mut stats = Stats::default();
        check(unsafe { tq_ucx_read_engine_stats(self.native.as_ptr(), &mut stats) })?;
        Ok(stats)
    }

    pub fn status(&self) -> c_int {
        self.status
    }
}

impl Drop for ReadEngine {
    fn drop(&mut self) {
        let _context = trace::enter(self.context);
        // Never free even one job before native cancellation and destruction.
        // These calls may wait on UCX; no timeout permits live DMA to escape.
        let canceled = unsafe { tq_ucx_read_cancel(self.native.as_ptr()) };
        if self.status >= 0 && canceled != 0 {
            self.status = canceled;
        }
        unsafe { tq_ucx_read_engine_destroy(self.native.as_ptr()) };
        for submission in self.submissions.values() {
            submission.diagnostic.emit_rma_group(
                submission.job.reads.iter().map(|r| r.length),
                &submission.job.attribution,
                self.status,
            );
        }
        if let Some(progress) = self.progress.first() {
            progress.emit(true, self.status, 0, self.read_count);
        }
        // Rust now drops jobs, keys, output grants, registrations and channel.
    }
}

#[cfg(test)]
#[path = "ucx_rma_owner_tests.rs"]
mod tests;
