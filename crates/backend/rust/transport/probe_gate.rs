// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

//! One-shot, abortable diagnostic start gate; never holds native handles.
use crate::Result;
use std::{
    sync::{
        Condvar, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

pub(super) struct StartGate {
    state: Mutex<usize>,
    aborted: AtomicBool,
    changed: Condvar,
}

impl StartGate {
    pub(super) fn new(owners: usize) -> Self {
        Self {
            state: Mutex::new(owners),
            aborted: AtomicBool::new(false),
            changed: Condvar::new(),
        }
    }

    pub(super) fn abort(&self) {
        let _state = self.state.lock().unwrap();
        self.aborted.store(true, Ordering::Release);
        self.changed.notify_all();
    }

    pub(super) fn check(&self) -> Result<()> {
        if self.aborted.load(Ordering::Acquire) {
            Err("registered probe group aborted".into())
        } else {
            Ok(())
        }
    }

    pub(super) fn wait(&self, timeout: Duration) -> Result<()> {
        let deadline = Instant::now() + timeout;
        let mut state = self.state.lock().unwrap();
        if self.aborted.load(Ordering::Acquire) {
            return Err("registered probe group aborted".into());
        }
        *state = state.checked_sub(1).ok_or("probe gate entered twice")?;
        self.changed.notify_all();
        while *state != 0 && !self.aborted.load(Ordering::Acquire) {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                self.aborted.store(true, Ordering::Release);
                self.changed.notify_all();
                return Err("registered probe group readiness timeout".into());
            }
            state = self.changed.wait_timeout(state, remaining).unwrap().0;
        }
        if self.aborted.load(Ordering::Acquire) {
            Err("registered probe group aborted".into())
        } else {
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{sync::mpsc, thread};

    #[test]
    fn waits_for_every_owner_and_rejects_reentry() {
        let gate = StartGate::new(2);
        thread::scope(|scope| {
            let (ready, arrived) = mpsc::channel();
            let gate = &gate;
            let owner = scope.spawn(move || {
                ready.send(()).unwrap();
                gate.wait(Duration::from_secs(1))
            });
            arrived.recv().unwrap();
            gate.wait(Duration::from_secs(1)).unwrap();
            owner.join().unwrap().unwrap();
        });
        assert!(gate.wait(Duration::from_secs(1)).is_err());
    }

    #[test]
    fn missing_or_failed_owner_releases_all_waiters() {
        let gate = StartGate::new(3);
        thread::scope(|scope| {
            let owner = scope.spawn(|| gate.wait(Duration::from_millis(20)));
            assert!(gate.wait(Duration::from_secs(1)).is_err());
            assert!(owner.join().unwrap().is_err());
        });
        assert!(gate.check().is_err());
        let gate = StartGate::new(2);
        thread::scope(|scope| {
            let owner = scope.spawn(|| gate.wait(Duration::from_secs(1)));
            gate.abort();
            assert!(owner.join().unwrap().is_err());
        });
        assert!(gate.wait(Duration::from_secs(1)).is_err());
    }
}
