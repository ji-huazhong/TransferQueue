// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

//! Owner-local framed control reception. No buffer escapes before native drain.
use super::*;
use std::{cell::Cell, rc::Rc, time::Instant};

const IN_PROGRESS: c_int = 1;
const SINGLE_FRAME_COUNTS: [u8; 16] = {
    let mut counts = [0; 16];
    counts[0] = 1;
    counts[8] = 1;
    counts
};

unsafe extern "C" {
    fn tq_ucx_receive_begin(
        channel: *mut c_void,
        data: *mut c_void,
        length: usize,
        timeout: f64,
        frame: *mut FrameTrace,
        progress: *mut ProgressTrace,
        operation: *mut *mut c_void,
    ) -> c_int;
    fn tq_ucx_receive_poll(operation: *mut c_void) -> c_int;
    fn tq_ucx_receive_destroy(operation: *mut c_void) -> c_int;
}

// Only descriptor bodies consume this pool. Each active peer additionally has
// at most 32 framing bytes during a phase transition. Delivered messages retain their credit
// until the consumer drops them, so slow decoding cannot bypass the bound.
pub(super) struct MetadataBudget {
    capacity: usize,
    used: Cell<usize>,
}
impl MetadataBudget {
    pub fn new() -> Rc<Self> {
        Rc::new(Self {
            capacity: protocol::MAX_BYTES,
            used: Cell::new(0),
        })
    }
    fn acquire(self: &Rc<Self>, bytes: usize) -> Option<Permit> {
        if bytes > self.capacity - self.used.get() {
            return None;
        }
        self.used.set(self.used.get() + bytes);
        Some(Permit {
            budget: Rc::clone(self),
            bytes,
        })
    }
}
pub(super) struct Permit {
    budget: Rc<MetadataBudget>,
    bytes: usize,
}
impl Drop for Permit {
    fn drop(&mut self) {
        self.budget.used.set(self.budget.used.get() - self.bytes);
    }
}

pub(super) struct Message {
    pub bytes: Box<[u8]>,
    _permit: Permit,
}
impl Message {
    // Release the serialized bytes but keep their admission weight while the
    // decoded plan lives. This is an encoded-size bound, not decoded heap RSS.
    pub fn retain_admission(self) -> Permit {
        self._permit
    }
}

struct FrameReceive {
    native: Option<NonNull<c_void>>,
    _channel: Arc<Channel>,
    bytes: Box<[u8]>,
    // Native code borrows both the Vec backing store and inline progress field.
    // Boxing keeps the latter stable as the surrounding state machine moves.
    diagnostic: Box<TransferTrace>,
    context: trace::Context,
    status: c_int,
}
impl FrameReceive {
    fn new(channel: Arc<Channel>, bytes: usize, remaining: Duration) -> Result<Self> {
        let mut data = Vec::new();
        data.try_reserve_exact(bytes).map_err(|e| e.to_string())?;
        data.resize(bytes, 0);
        let mut data = data.into_boxed_slice();
        let mut diagnostic = Box::new(TransferTrace::new(1));
        let mut native = std::ptr::null_mut();
        let status = unsafe {
            tq_ucx_receive_begin(
                channel.as_ptr(),
                data.as_mut_ptr().cast(),
                data.len(),
                remaining.as_secs_f64(),
                diagnostic.frames_ptr(),
                diagnostic.progress_ptr(),
                &mut native,
            )
        };
        if status != 0 {
            diagnostic.emit(true, None, [bytes], status);
            return Err(check(status).unwrap_err());
        }
        Ok(Self {
            native: Some(NonNull::new(native).ok_or("empty control receive")?),
            _channel: channel,
            bytes: data,
            diagnostic,
            context: trace::context(),
            status: IN_PROGRESS,
        })
    }
    fn poll(&mut self) -> Result<bool> {
        self.status = unsafe { tq_ucx_receive_poll(self.native.unwrap().as_ptr()) };
        if self.status == IN_PROGRESS {
            Ok(false)
        } else {
            check(self.status).map(|()| true)
        }
    }
    fn release(&mut self) -> Result<()> {
        if let Some(native) = self.native.take() {
            // May block during exceptional drain. The buffer, channel and trace
            // are still owned, including when destruction follows a Rust error.
            self.status = unsafe { tq_ucx_receive_destroy(native.as_ptr()) };
            let _context = trace::enter(self.context);
            self.diagnostic
                .emit(true, None, [self.bytes.len()], self.status);
        }
        check(self.status)
    }
    fn take(mut self) -> Result<Box<[u8]>> {
        if self.status != 0 {
            return Err("control receive is not complete".into());
        }
        self.release()?;
        Ok(std::mem::take(&mut self.bytes))
    }
}
impl Drop for FrameReceive {
    fn drop(&mut self) {
        let _ = self.release();
    }
}

enum Phase {
    Counts(FrameReceive),
    Lengths(FrameReceive),
    Admission(usize),
    Body(FrameReceive, Permit),
    Complete,
    Failed(String),
}

// A single-frame response, as required by the RMA descriptor/error protocol.
// !Send/!Sync: only its serialized I/O owner may poll or destroy this object.
pub(super) struct ResponseReceive {
    channel: Arc<Channel>,
    budget: Rc<MetadataBudget>,
    deadline: Instant,
    context: trace::Context,
    phase: Phase,
}
impl ResponseReceive {
    pub fn new(
        channel: Arc<Channel>,
        budget: Rc<MetadataBudget>,
        timeout: Duration,
    ) -> Result<Self> {
        let deadline = Instant::now()
            .checked_add(timeout)
            .ok_or("control deadline overflow")?;
        let frame = FrameReceive::new(Arc::clone(&channel), 16, timeout)?;
        Ok(Self {
            channel,
            budget,
            deadline,
            context: trace::context(),
            phase: Phase::Counts(frame),
        })
    }

    fn remaining(&self) -> Result<Duration> {
        self.deadline
            .checked_duration_since(Instant::now())
            .filter(|time| !time.is_zero())
            .ok_or_else(|| "RMA descriptor timeout".into())
    }

    // One frame poll/transition at most, never a synchronous wait. A body that
    // lacks credit remains unposted while the owner serves other peers/Reads.
    pub fn poll(&mut self) -> Result<Option<Message>> {
        let _context = trace::enter(self.context);
        if let Phase::Failed(error) = &self.phase {
            return Err(error.clone());
        }
        if matches!(self.phase, Phase::Complete) {
            return Err("control response already consumed".into());
        }
        let result = self.advance();
        if let Err(error) = &result {
            // Includes malformed framing and budget-wait timeout, which might
            // have no native receive left to poison the connection for us.
            unsafe { tq_ucx_fail(self.channel.as_ptr()) };
            self.phase = Phase::Failed(error.clone());
        }
        result
    }

    fn advance(&mut self) -> Result<Option<Message>> {
        let remaining = self.remaining()?;
        match &mut self.phase {
            Phase::Counts(frame) | Phase::Lengths(frame) | Phase::Body(frame, _) => {
                if !frame.poll()? {
                    return Ok(None);
                }
            }
            Phase::Admission(length) => {
                let length = *length;
                let Some(permit) = self.budget.acquire(length) else {
                    return Ok(None);
                };
                let frame = FrameReceive::new(Arc::clone(&self.channel), length, remaining)?;
                self.phase = Phase::Body(frame, permit);
                return Ok(None);
            }
            _ => unreachable!(),
        }
        match std::mem::replace(
            &mut self.phase,
            Phase::Failed("control transition failed".into()),
        ) {
            Phase::Counts(frame) => {
                let counts = frame.take()?;
                if counts.as_ref() != SINGLE_FRAME_COUNTS {
                    return Err("RMA control response requires one logical and wire frame".into());
                }
                self.phase = Phase::Lengths(FrameReceive::new(
                    Arc::clone(&self.channel),
                    16,
                    self.remaining()?,
                )?);
            }
            Phase::Lengths(frame) => {
                let lengths = frame.take()?;
                let layout = Layout::decode(SINGLE_FRAME_COUNTS, &lengths)?;
                self.phase = Phase::Admission(layout.wire[0]);
            }
            Phase::Body(frame, permit) => {
                let bytes = frame.take()?;
                self.phase = Phase::Complete;
                return Ok(Some(Message {
                    bytes,
                    _permit: permit,
                }));
            }
            _ => unreachable!(),
        }
        Ok(None)
    }
}
impl Drop for ResponseReceive {
    fn drop(&mut self) {
        if !matches!(self.phase, Phase::Complete | Phase::Failed(_)) {
            // Even dropping between frames/while awaiting credit must close the
            // unfinished exchange. FrameReceive then drains its own request.
            unsafe { tq_ucx_fail(self.channel.as_ptr()) };
        }
    }
}

#[cfg(test)]
#[path = "ucx_control_tests.rs"]
mod tests;
