// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

// Ignored diagnostic test: recorded wire sizes with an explicit synthetic layout.
use super::*;
use std::{
    collections::VecDeque,
    sync::{Barrier, mpsc},
    time::Instant,
};

#[derive(Default)]
pub(super) struct Settings {
    original: bool,
    minimum_bytes: usize,
    tasks_per_worker: usize,
    active: std::sync::atomic::AtomicUsize,
}

pub(super) struct Activity<'a>(&'a std::sync::atomic::AtomicUsize);
impl Drop for Activity<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    }
}

impl Settings {
    pub(super) fn plan(
        &self,
        base: usize,
        total: usize,
        workers: usize,
    ) -> (usize, Option<Activity<'_>>) {
        let base = if self.original || self.minimum_bytes != 0 || self.tasks_per_worker != 0 {
            total.div_ceil(workers).max(1)
        } else {
            base
        };
        if self.tasks_per_worker == 0 {
            return (base.max(self.minimum_bytes), None);
        }
        // Diagnostic only: sample live copy calls without reserving permits or
        // imposing admission limits. Rayon retains scheduling and work stealing.
        let active = self
            .active
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            + 1;
        let tasks = (workers * self.tasks_per_worker)
            .div_ceil(active)
            .clamp(1, workers);
        (total.div_ceil(tasks).max(1), Some(Activity(&self.active)))
    }
}

fn copy_windows(
    executor: &CopyExecutor,
    source: &[u8],
    output: &mut [MaybeUninit<u8>],
    sizes: &[usize],
    row_bytes: usize,
    reverse: bool,
    depth: usize,
) -> bool {
    let mut remaining = output;
    if depth == 0 {
        for &size in sizes {
            let (window, rest) = remaining.split_at_mut(size);
            remaining = rest;
            let mut ranges: Vec<_> = window.chunks_mut(row_bytes).collect();
            if reverse {
                ranges.reverse();
            }
            if executor
                .scatter(&source[..size], ranges, None, "probe.copy")
                .is_err()
            {
                return false;
            }
        }
        return remaining.is_empty();
    }
    // Match the current transport's bounded in-place producer scope: copying
    // runs inside the existing pool and each producer has at most two windows.
    // Input is immediately available here; no NIC/progress delay is simulated.
    executor
        .scope(|scope| {
            let mut outstanding: VecDeque<mpsc::Receiver<bool>> = VecDeque::new();
            let mut ok = true;
            for &size in sizes {
                if outstanding.len() == depth {
                    ok &= outstanding.pop_front().unwrap().recv().unwrap();
                }
                let (window, rest) = remaining.split_at_mut(size);
                remaining = rest;
                let mut ranges: Vec<_> = window.chunks_mut(row_bytes).collect();
                if reverse {
                    ranges.reverse();
                }
                let (done, ticket) = mpsc::channel();
                scope.spawn(move |_| {
                    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        executor
                            .scatter(&source[..size], ranges, None, "probe.copy")
                            .is_ok()
                    }));
                    let _ = done.send(result.unwrap_or(false));
                });
                outstanding.push_back(ticket);
            }
            for ticket in outstanding {
                ok &= ticket.recv().unwrap();
            }
            ok && remaining.is_empty()
        })
        .unwrap()
}

fn usage() -> libc::rusage {
    let mut value = std::mem::MaybeUninit::uninit();
    // SAFETY: getrusage initializes the struct on success.
    assert_eq!(
        unsafe { libc::getrusage(libc::RUSAGE_SELF, value.as_mut_ptr()) },
        0
    );
    unsafe { value.assume_init() }
}

fn cpu_seconds(value: &libc::rusage) -> f64 {
    let seconds = |v: libc::timeval| v.tv_sec as f64 + v.tv_usec as f64 * 1e-6;
    seconds(value.ru_utime) + seconds(value.ru_stime)
}

#[test]
#[ignore = "explicit memory-copy performance experiment; no RDMA or API throughput claim"]
fn replay_copy_windows() {
    let integer =
        |name: &str, fallback: usize| std::env::var(name).map_or(fallback, |v| v.parse().unwrap());
    let grain = integer("TQ_COPY_PROBE_GRAIN", 0);
    let owners = integer("TQ_COPY_PROBE_OWNERS", 16);
    let workers = integer("TQ_COPY_PROBE_WORKERS", 32);
    let depth = integer("TQ_COPY_PROBE_DEPTH", 0);
    let tasks_per_worker = integer("TQ_COPY_PROBE_TASKS_PER_WORKER", 0);
    let original = integer("TQ_COPY_PROBE_ORIGINAL", 0) != 0;
    let reverse = std::env::var("TQ_COPY_PROBE_ORDER").as_deref() != Ok("forward");
    assert!([1, 8, 16].contains(&owners));
    assert!(depth <= 2);
    assert!(tasks_per_worker <= 64 && (tasks_per_worker == 0 || grain == 0));
    let fixture: serde_json::Value =
        serde_json::from_str(include_str!("../fixtures/medium_remote_packets.json")).unwrap();
    let packets = fixture["config"]["packets"].as_array().unwrap();
    let row_bytes = fixture["config"]["row_bytes"].as_u64().unwrap() as usize;
    let mut sizes = vec![Vec::new(); owners];
    // Twice the recorded remote fixture reproduces the full API's total copied
    // bytes and message-size distribution, not its actual physical addresses.
    for (i, recorded) in packets.iter().cycle().take(2 * packets.len()).enumerate() {
        for packet in recorded.as_array().unwrap() {
            sizes[i % owners].extend(
                packet
                    .as_array()
                    .unwrap()
                    .iter()
                    .skip(1)
                    .map(|size| size.as_u64().unwrap() as usize),
            );
        }
    }
    let total: usize = sizes.iter().flatten().sum();
    assert_eq!(total, 8_053_063_680);
    let mut executor = CopyExecutor::new(workers).unwrap();
    executor.probe.original = original;
    executor.probe.minimum_bytes = grain;
    executor.probe.tasks_per_worker = tasks_per_worker;
    let initialized = Instant::now();
    executor.run(|| ()).unwrap();
    let pool_ready_seconds = initialized.elapsed().as_secs_f64();
    let gate = Barrier::new(owners + 1);
    let failed = std::sync::atomic::AtomicBool::new(false);
    let mut measurements = vec![];
    std::thread::scope(|scope| {
        for sizes in &sizes {
            let (executor, gate, failed) = (&executor, &gate, &failed);
            scope.spawn(move || {
                let max = sizes.iter().copied().max().unwrap();
                let source: Vec<u8> = (0..max)
                    .map(|i| ((i % 251 + i / row_bytes * 17) % 251) as u8)
                    .collect();
                let size: usize = sizes.iter().sum();
                let mut output = Vec::<u8>::with_capacity(size);
                let output = &mut output.spare_capacity_mut()[..size];
                gate.wait(); // Allocation and source generation are outside timing.
                for _ in 0..2 {
                    gate.wait();
                    let mut ok =
                        copy_windows(executor, &source, output, sizes, row_bytes, reverse, depth);
                    gate.wait(); // All copies joined; main thread stops timing.
                    if ok {
                        let mut remaining = &output[..];
                        for &size in sizes {
                            let (window, rest) = remaining.split_at(size);
                            remaining = rest;
                            let mut ranges: Vec<_> = window.chunks(row_bytes).collect();
                            if reverse {
                                ranges.reverse();
                            }
                            let mut offset = 0;
                            for range in ranges {
                                // SAFETY: a successful scatter initialized every byte.
                                ok &= range.iter().enumerate().all(|(i, value)| unsafe {
                                    value.assume_init() == source[offset + i]
                                });
                                offset += range.len();
                            }
                        }
                    }
                    if !ok {
                        failed.store(true, std::sync::atomic::Ordering::Relaxed);
                    }
                    gate.wait(); // Full-value validation is outside both timed rounds.
                }
            });
        }
        gate.wait();
        for round in 1..=2 {
            let before = usage();
            let started = Instant::now();
            gate.wait();
            gate.wait();
            let seconds = started.elapsed().as_secs_f64();
            let after = usage();
            measurements.push(serde_json::json!({
                "round":round, "seconds":seconds, "copied_bytes":total,
                "effective_copy_GBps":total as f64 / seconds / 1e9,
                "cpu_seconds":cpu_seconds(&after)-cpu_seconds(&before),
                "minor_faults":after.ru_minflt-before.ru_minflt,
                "major_faults":after.ru_majflt-before.ru_majflt,
            }));
            gate.wait();
        }
    });
    assert!(!failed.load(std::sync::atomic::Ordering::Relaxed));
    println!(
        "TQCOPY {}",
        serde_json::json!({
            "schema":"tq.copy-probe.v1", "owners":owners, "workers":workers,
            "minimum_task_bytes":grain, "reverse_rows":reverse, "pool_ready_seconds":pool_ready_seconds,
            "producer_window_depth":depth,
            "tasks_per_worker":tasks_per_worker,
            "product_scheduler": if original { "original" } else { "active_calls" },
            "messages":sizes.iter().map(Vec::len).sum::<usize>(), "measurements":measurements,
            "values_verified":true,
            "scope":"Actual executor; recorded message sizes, synthetic per-window row permutation. Both rounds have wall/CPU/fault profiling. No RDMA, API, NUMA binding or GC change; per-event tracing disabled.",
        })
    );
}
