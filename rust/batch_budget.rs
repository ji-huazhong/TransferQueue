// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

//! Client-wide payload admission shared by Python scheduling and native batches.
use std::{
    sync::{Arc, Condvar, Mutex},
    time::{Duration, Instant},
};

#[derive(Default)]
struct State {
    bytes: usize,
    live: usize,
    waiters: usize,
    closed: bool,
}

pub struct Budget {
    pub(crate) capacity: usize,
    slots: usize,
    timeout: Duration,
    pid: u32,
    state: Mutex<State>,
    changed: Condvar,
}

/// Credit covers preparation through response consumption, not only network I/O.
/// Drop only after the associated request has drained and released its payload.
pub struct Permit {
    budget: Arc<Budget>,
    weight: usize,
}

impl Budget {
    pub fn new(capacity: usize, slots: usize, timeout: f64) -> crate::Result<Arc<Self>> {
        let timeout = Duration::try_from_secs_f64(timeout)
            .map_err(|_| "chunk budget timeout must be finite and positive")?;
        if capacity == 0 || slots == 0 || timeout.is_zero() {
            return Err("chunk budget capacity, slots and timeout must be positive".into());
        }
        if Instant::now().checked_add(timeout).is_none() {
            return Err("chunk budget timeout is too large".into());
        }
        Ok(Arc::new(Self {
            capacity,
            slots,
            timeout,
            pid: std::process::id(),
            state: Mutex::new(State::default()),
            changed: Condvar::new(),
        }))
    }

    pub fn check_process(&self) -> crate::Result<()> {
        if self.pid != std::process::id() {
            return Err("chunk budget cannot be used after fork; create a new client".into());
        }
        Ok(())
    }

    pub fn check_open(&self) -> crate::Result<()> {
        self.check_process()?;
        if self.state.lock().unwrap_or_else(|e| e.into_inner()).closed {
            return Err("client closed".into());
        }
        Ok(())
    }

    pub fn reserve(self: &Arc<Self>, weight: usize, wait: bool) -> crate::Result<Option<Permit>> {
        self.check_process()?; // Never touch inherited synchronization primitives.
        let weight = weight.max(1);
        if weight > self.capacity {
            return Err("chunk exceeds the client payload budget".into());
        }
        let deadline = Instant::now()
            .checked_add(self.timeout)
            .ok_or("chunk budget timeout is too large")?;
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if state.closed {
                return Err("client closed".into());
            }
            // A pipelined caller can drain its pending work. Let blocked callers
            // accumulate credit instead of immediately taking it back each chunk.
            if (wait || state.waiters == 0)
                && weight <= self.capacity - state.bytes
                && state.live < self.slots
            {
                state.bytes += weight;
                state.live += 1;
                return Ok(Some(Permit {
                    budget: Arc::clone(self),
                    weight,
                }));
            }
            if !wait {
                return Ok(None);
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err("chunk budget timeout".into());
            }
            state.waiters += 1;
            (state, _) = self
                .changed
                .wait_timeout(state, remaining)
                .unwrap_or_else(|e| e.into_inner());
            state.waiters -= 1;
        }
    }

    pub fn usage(&self) -> crate::Result<(usize, usize)> {
        self.check_process()?;
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        Ok((state.bytes, state.live))
    }

    /// An inherited client may be closed, but must not touch the parent's locks.
    /// False tells the Python adapter to leave its inherited executor untouched.
    pub fn close(&self) -> bool {
        if self.pid != std::process::id() {
            return false;
        }
        self.state.lock().unwrap_or_else(|e| e.into_inner()).closed = true;
        self.changed.notify_all();
        true
    }
}

impl Drop for Permit {
    fn drop(&mut self) {
        if self.budget.pid != std::process::id() {
            return;
        }
        let mut state = self.budget.state.lock().unwrap_or_else(|e| e.into_inner());
        // Permits cannot be cloned or constructed outside this module.
        state.bytes -= self.weight;
        state.live -= 1;
        drop(state);
        self.budget.changed.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{sync::mpsc, thread};

    #[test]
    fn bytes_and_slots_are_independent_and_zero_bytes_still_reserve() {
        let budget = Budget::new(10, 2, 1.0).unwrap();
        let first = budget.reserve(6, true).unwrap().unwrap();
        assert!(budget.reserve(5, false).unwrap().is_none());
        let second = budget.reserve(0, true).unwrap().unwrap();
        assert_eq!(budget.usage().unwrap(), (7, 2));
        assert!(budget.reserve(1, false).unwrap().is_none());
        drop(first);
        assert_eq!(budget.usage().unwrap(), (1, 1));
        drop(second);
        assert_eq!(budget.usage().unwrap(), (0, 0));
        assert!(budget.reserve(11, false).is_err());
    }

    #[test]
    fn drop_wakes_a_different_caller_sharing_the_same_budget() {
        let budget = Budget::new(10, 2, 1.0).unwrap();
        let first = budget.reserve(6, true).unwrap().unwrap();
        let (ready_tx, ready_rx) = mpsc::channel();
        let (done_tx, done_rx) = mpsc::channel();
        let other = Arc::clone(&budget);
        let handle = thread::spawn(move || {
            assert!(other.reserve(5, false).unwrap().is_none());
            ready_tx.send(()).unwrap();
            let permit = other.reserve(5, true).unwrap().unwrap();
            done_tx.send(permit).unwrap();
        });
        ready_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        assert!(done_rx.try_recv().is_err());
        drop(first);
        let second = done_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        handle.join().unwrap();
        assert_eq!(budget.usage().unwrap(), (5, 1));
        drop(second);
        assert_eq!(budget.usage().unwrap(), (0, 0));
    }

    #[test]
    fn pipelined_producers_leave_released_credit_for_waiting_callers() {
        let budget = Budget::new(8, 2, 2.0).unwrap();
        let held = budget.reserve(4, true).unwrap().unwrap();
        let other = Arc::clone(&budget);
        let (tx, rx) = mpsc::channel();
        let waiter = thread::spawn(move || {
            tx.send(other.reserve(8, true).unwrap().unwrap()).unwrap();
        });
        let deadline = Instant::now() + Duration::from_secs(1);
        while budget.state.lock().unwrap().waiters == 0 {
            assert!(Instant::now() < deadline);
            thread::yield_now();
        }
        // A producer with work in flight can drain it instead of repeatedly
        // using spare credit that the larger waiting request needs to accumulate.
        let admitted = budget.reserve(4, false).unwrap();
        drop(held);
        let yielded = admitted.is_none();
        drop(admitted);
        let granted = rx.recv_timeout(Duration::from_secs(2)).unwrap();
        waiter.join().unwrap();
        assert!(yielded);
        assert_eq!(budget.usage().unwrap(), (8, 1));
        assert_eq!(budget.state.lock().unwrap().waiters, 0);
        drop(granted);
        let resumed = budget.reserve(4, false).unwrap().unwrap();
        assert_eq!(budget.usage().unwrap(), (4, 1));
        drop(resumed);
    }

    #[test]
    fn close_wakes_waiters_but_keeps_credit_until_owners_release_it() {
        let budget = Budget::new(8, 1, 1.0).unwrap();
        let permit = budget.reserve(8, true).unwrap().unwrap();
        let other = Arc::clone(&budget);
        let (tx, rx) = mpsc::channel();
        let handle = thread::spawn(move || {
            tx.send(other.reserve(1, true).err().unwrap()).unwrap();
        });
        assert!(budget.close());
        assert_eq!(
            rx.recv_timeout(Duration::from_secs(2)).unwrap(),
            "client closed"
        );
        handle.join().unwrap();
        assert_eq!(budget.usage().unwrap(), (8, 1));
        assert_eq!(budget.state.lock().unwrap().waiters, 0);
        drop(permit);
        assert_eq!(budget.usage().unwrap(), (0, 0));
        assert!(budget.reserve(1, false).is_err());
        assert!(budget.close());
    }

    #[test]
    fn timeout_and_invalid_requests_do_not_take_or_return_credit() {
        let budget = Budget::new(8, 1, 0.002).unwrap();
        let permit = budget.reserve(8, true).unwrap().unwrap();
        assert_eq!(
            budget.reserve(1, true).err().unwrap(),
            "chunk budget timeout"
        );
        assert!(budget.reserve(9, true).is_err());
        assert_eq!(budget.usage().unwrap(), (8, 1));
        assert_eq!(budget.state.lock().unwrap().waiters, 0);
        drop(permit);
        assert_eq!(budget.usage().unwrap(), (0, 0));
    }

    #[test]
    fn invalid_configuration_and_capacity_overflow_are_rejected() {
        for timeout in [0.0, -1.0, f64::INFINITY, f64::NAN, f64::MAX] {
            assert!(Budget::new(1, 1, timeout).is_err());
        }
        assert!(Budget::new(0, 1, 1.0).is_err());
        assert!(Budget::new(1, 0, 1.0).is_err());
        let budget = Budget::new(usize::MAX, 2, 1.0).unwrap();
        let permit = budget.reserve(usize::MAX, true).unwrap().unwrap();
        assert!(budget.reserve(1, false).unwrap().is_none());
        drop(permit);
        assert_eq!(budget.usage().unwrap(), (0, 0));
    }
}
