// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

//! C-layout transport diagnostics; no allocation or C sampling when disabled.
use crate::trace;
#[repr(C)]
#[derive(Default, Clone)]
pub(super) struct FrameTrace {
    start: u64,
    post_end: u64,
    completed: u64,
    actual: u64,
    kind: u64,
    status: i32,
}
#[repr(C)]
#[derive(Default)]
pub(super) struct ProgressTrace {
    start: u64,
    end: u64,
    calls: u64,
    made: u64,
    yields: u64,
    sleeps: u64,
    sleep_ns: u64,
    last: u64,
    max_gap: u64,
    call_ns: u64,
    max_call: u64,
    max_call_start: u64,
    max_call_index: u64,
    max_call_made: u64,
    last_return: u64,
    max_outside: u64,
    max_outside_start: u64,
    max_outside_kind: u64,
}
pub(super) struct TransferTrace {
    frames: Vec<FrameTrace>,
    progress: ProgressTrace,
}
impl TransferTrace {
    pub fn new(count: usize) -> Self {
        Self {
            frames: if trace::enabled() {
                vec![FrameTrace::default(); count]
            } else {
                vec![]
            },
            progress: ProgressTrace::default(),
        }
    }
    pub fn frames_ptr(&mut self) -> *mut FrameTrace {
        if self.frames.is_empty() {
            std::ptr::null_mut()
        } else {
            self.frames.as_mut_ptr()
        }
    }
    pub fn progress_ptr(&mut self) -> *mut ProgressTrace {
        if self.frames.is_empty() {
            std::ptr::null_mut()
        } else {
            &mut self.progress
        }
    }
    pub fn emit(
        &self,
        receiving: bool,
        payload_from: Option<usize>,
        lengths: impl IntoIterator<Item = usize>,
        status: i32,
    ) {
        self.emit_at(receiving, payload_from, lengths, status, 0);
    }

    // Segmented receives preserve the original packet's wire ordinal so the
    // independent sender/receiver ledger can still compare every message.
    pub fn emit_at(
        &self,
        receiving: bool,
        payload_from: Option<usize>,
        lengths: impl IntoIterator<Item = usize>,
        status: i32,
        first_index: usize,
    ) {
        self.emit_transfer(receiving, payload_from, lengths, status, first_index);
    }

    pub fn emit_rma_group(
        &self,
        lengths: impl IntoIterator<Item = usize>,
        attribution: &[(trace::Context, usize)],
        status: i32,
    ) {
        let emitting = trace::Span::new("trace.ucx_emit", 0);
        trace::record_many(
            "ucx.rma.read",
            self.frames.iter().zip(lengths).zip(attribution).filter_map(
                |((t, length), &(context, ordinal))| {
                    (t.start != 0).then_some(trace::Sample {
                        context,
                        start: t.start,
                        duration: t.completed.saturating_sub(t.start),
                        bytes: length as u64,
                        status: t.status,
                        values: [t.post_end, t.actual, t.kind, ordinal as u64],
                    })
                },
            ),
        );
        // Called after per-peer guards dropped: exactly one owner progress span.
        self.emit_progress(true, status, 0);
        emitting.finish(0);
    }

    fn emit_transfer(
        &self,
        receiving: bool,
        payload_from: Option<usize>,
        lengths: impl IntoIterator<Item = usize>,
        status: i32,
        first_index: usize,
    ) {
        let emitting = trace::Span::new("trace.ucx_emit", 0);
        for (index, (t, length)) in self.frames.iter().zip(lengths).enumerate() {
            if t.start == 0 {
                continue;
            } // never posted, not a zero-byte completion
            let payload = payload_from.is_some_and(|first| index >= first);
            let name = match (receiving, payload) {
                (true, true) => "ucx.recv.payload",
                (true, false) => "ucx.recv.metadata",
                (false, true) => "ucx.send.payload",
                (false, false) => "ucx.send.metadata",
            };
            trace::record(
                name,
                t.start,
                t.completed.saturating_sub(t.start),
                length as u64,
                t.status,
                [t.post_end, t.actual, t.kind, (first_index + index) as u64],
            );
        }
        self.emit_progress(receiving, status, first_index);
        emitting.finish(0);
    }

    fn emit_progress(&self, receiving: bool, status: i32, first_index: usize) {
        self.progress
            .emit(receiving, status, first_index, self.frames.len());
    }
}

impl ProgressTrace {
    pub fn emit(&self, receiving: bool, status: i32, first_index: usize, frames: usize) {
        let p = self;
        if p.start == 0 {
            return;
        }
        // Progress drives all requests on a worker; it must not be charged once per frame.
        trace::record(
            "ucx.progress",
            p.start,
            p.end.saturating_sub(p.start),
            0,
            status,
            [p.calls, p.made, p.yields, p.sleeps],
        );
        trace::record(
            "ucx.progress_gaps",
            p.start,
            p.end.saturating_sub(p.start),
            0,
            status,
            [p.max_gap, p.sleep_ns, u64::from(receiving), frames as u64],
        );
        if p.calls != 0 {
            trace::record(
                "ucx.progress_calls",
                p.start,
                p.end.saturating_sub(p.start),
                0,
                status,
                [
                    p.call_ns,
                    p.max_call,
                    p.last_return.saturating_sub(p.last),
                    p.end.saturating_sub(p.last_return),
                ],
            );
            trace::record(
                "ucx.progress_slowest_call",
                p.max_call_start,
                p.max_call,
                0,
                status,
                [
                    p.max_call_index,
                    p.max_call_made,
                    u64::from(receiving),
                    first_index as u64,
                ],
            );
        }
        if p.max_outside != 0 {
            trace::record(
                "ucx.progress_longest_outside",
                p.max_outside_start,
                p.max_outside,
                0,
                status,
                [
                    p.max_outside_kind,
                    u64::from(receiving),
                    frames as u64,
                    first_index as u64,
                ],
            );
        }
    }
}
