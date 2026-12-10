// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

// Test-only replay of the real PUT snapshot; no transport or API-rate claim.
use super::*;
use crate::{
    batch_budget::Budget,
    batch_put::{PutPlan, PutRun, Work},
    protocol::{ColumnLayout, RowLayout},
};
use std::collections::VecDeque;

struct Config {
    rows: usize,
    columns: usize,
    row_bytes: usize,
    chunk_bytes: usize,
    budget_bytes: usize,
    depth: usize,
    workers: usize,
    cache_bytes: usize,
}

fn usage() -> libc::rusage {
    let mut value = std::mem::MaybeUninit::uninit();
    // SAFETY: getrusage initializes the structure when it succeeds.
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

fn validate(
    prepared: PreparedRequest,
    work: Work,
    source: &[Vec<u8>],
    row_bytes: usize,
    buffers: &BufferPool,
) -> usize {
    let Prepared::Routed(request, shards) = prepared.0 else {
        panic!("expected routed PUT")
    };
    assert_eq!(request.keys, work.request.keys);
    let mut seen = vec![false; request.keys.len()];
    let mut bytes = 0;
    for shard in shards {
        let part: Request = rmp_serde::from_slice(shard.packet[0].as_ref()).unwrap();
        assert_eq!(
            part.keys,
            shard
                .positions
                .iter()
                .map(|&row| request.keys[row].clone())
                .collect::<Vec<_>>()
        );
        assert_eq!(shard.packet.len(), source.len() + 1);
        for &row in &shard.positions {
            assert!(!seen[row]);
            seen[row] = true;
        }
        for (field, frame) in part.fields.iter().zip(shard.packet.iter().skip(1)) {
            let column = request.fields.iter().position(|f| f.name == field.name).unwrap();
            let payload = frame.as_ref();
            assert_eq!(payload.len(), shard.positions.len() * row_bytes);
            for (position, &row) in shard.positions.iter().enumerate() {
                let start = work.ranges[column].start + row * row_bytes;
                assert_eq!(
                    &payload[position * row_bytes..(position + 1) * row_bytes],
                    &source[column][start..start + row_bytes]
                );
                bytes += row_bytes;
            }
        }
        // Emulate drained transport ownership: only the last immutable frame
        // can return its backing allocation to the actual client send pool.
        // This remains outside snapshot timing, like validation above.
        for frame in shard.packet.into_iter().skip(1) {
            frame.recycle(buffers);
        }
    }
    assert!(seen.into_iter().all(|value| value));
    // Payload/shards drop before the Work's credit is returned.
    drop(work);
    bytes
}

fn run(config: Config) -> serde_json::Value {
    let Config {
        rows,
        columns,
        row_bytes,
        chunk_bytes,
        budget_bytes,
        depth,
        workers,
        cache_bytes,
    } = config;
    assert!(rows > 0 && columns > 0 && row_bytes >= 16 && row_bytes.is_multiple_of(4) && depth > 0);
    let total = rows
        .checked_mul(columns)
        .unwrap()
        .checked_mul(row_bytes)
        .unwrap();
    assert!(
        total <= 16 * 1024usize.pow(3),
        "explicit replay source limit"
    );
    let source_start = Instant::now();
    let source: Vec<Vec<u8>> = (0..columns)
        .map(|column| {
            let mut data = vec![0; rows * row_bytes];
            for (row, data) in data.chunks_mut(row_bytes).enumerate() {
                data.fill(((row * 17 + column * 31) % 251) as u8);
                data[..8].copy_from_slice(&(row as u64).to_le_bytes());
                data[8..16].copy_from_slice(&(column as u64).to_le_bytes());
            }
            data
        })
        .collect();
    let source_seconds = source_start.elapsed().as_secs_f64();
    let client = Arc::new(
        Client::new(
            "ucx".into(),
            vec!["ucx://127.0.0.1:1".into(), "ucx://127.0.0.1:2".into()],
            8,
            Duration::from_secs(5),
            workers,
            8,
            cache_bytes,
        )
        .unwrap(),
    );
    let pool_start = Instant::now();
    client.copies.run(|| ()).unwrap();
    let pool_seconds = pool_start.elapsed().as_secs_f64();
    assert!(budget_bytes >= chunk_bytes);
    let budget = Budget::new(budget_bytes, depth, 5.0).unwrap();
    // The replay holds snapshots without submitting them; make room before
    // asking advance() to wait on credits owned by this same local ring.
    let held_limit = depth.min(budget_bytes / chunk_bytes);
    let keys: Vec<_> = (0..rows).map(|row| format!("key-{row}")).collect();
    let placements = client.placements(&keys);
    let endpoint_rows: Vec<_> = (0..2)
        .map(|endpoint| {
            placements
                .iter()
                .filter(|&&value| value == endpoint)
                .count()
        })
        .collect();
    let mut rounds = vec![];
    for round in 1..=2 {
        let layout = (0..columns)
            .map(|column| ColumnLayout {
                name: format!("field-{column}"),
                kind: "tensor".into(),
                dtype: "float32".into(),
                layout: RowLayout::Dense {
                    shape: vec![row_bytes / 4],
                    size: row_bytes,
                },
            })
            .collect();
        let plan_start = Instant::now();
        let plan = PutPlan::new(
            keys.clone(),
            "put-copy-probe".into(),
            layout,
            None,
            None,
            chunk_bytes,
        )
        .unwrap();
        let plan_seconds = plan_start.elapsed().as_secs_f64();
        let mut run = PutRun::new(
            client.clone(),
            plan,
            budget.clone(),
            RequestProfile::new(false),
        );
        let mut pending = VecDeque::new();
        let (mut snapshot_seconds, mut snapshot_cpu_seconds, mut advance_seconds) = (0.0, 0.0, 0.0);
        let (mut minor_faults, mut major_faults, mut chunks, mut verified_bytes, mut peak_credit) =
            (0, 0, 0, 0, 0);
        loop {
            if pending.len() == held_limit {
                let (prepared, work) = pending.pop_front().unwrap();
                verified_bytes += validate(
                    prepared,
                    work,
                    &source,
                    row_bytes,
                    client.send_buffers.as_ref().unwrap(),
                );
            }
            let start = Instant::now();
            let work = run.advance().unwrap();
            advance_seconds += start.elapsed().as_secs_f64();
            let Some(mut work) = work else { break };
            let payload: Vec<_> = source
                .iter()
                .zip(&work.ranges)
                .map(|(column, range)| &column[range.clone()])
                .collect();
            let before = usage();
            let start = Instant::now();
            let prepared = run.snapshot(&mut work, &payload).unwrap();
            snapshot_seconds += start.elapsed().as_secs_f64();
            let after = usage();
            snapshot_cpu_seconds += cpu_seconds(&after) - cpu_seconds(&before);
            minor_faults += after.ru_minflt - before.ru_minflt;
            major_faults += after.ru_majflt - before.ru_majflt;
            pending.push_back((prepared, work));
            peak_credit = peak_credit.max(budget.usage().unwrap().0);
            chunks += 1;
        }
        for (prepared, work) in pending {
            verified_bytes += validate(
                prepared,
                work,
                &source,
                row_bytes,
                client.send_buffers.as_ref().unwrap(),
            );
        }
        assert_eq!(verified_bytes, total);
        assert_eq!(budget.usage().unwrap(), (0, 0));
        rounds.push(serde_json::json!({"round":round,"chunks":chunks,"verified_bytes":verified_bytes,
            "snapshot_seconds":snapshot_seconds,"snapshot_cpu_seconds":snapshot_cpu_seconds,
            "effective_snapshot_GBps":total as f64 / snapshot_seconds / 1e9,
            "plan_seconds":plan_seconds,"advance_seconds":advance_seconds,
            "minor_faults":minor_faults,"major_faults":major_faults,"peak_payload_credit":peak_credit,
            "process_maxrss_native_units":usage().ru_maxrss}));
    }
    client.close();
    serde_json::json!({"scope":"Real PUT routing snapshot only; excludes transport, source initialization, validation and buffer-release time; no API/physical-link throughput claim",
        "rows":rows,"columns":columns,"row_bytes":row_bytes,"source_bytes":total,"endpoint_rows":endpoint_rows,
        "workers":workers,"depth":depth,"chunk_bytes":chunk_bytes,"budget_bytes":budget_bytes,"cache_bytes":cache_bytes,
        "source_seconds":source_seconds,"pool_seconds":pool_seconds,"rounds":rounds})
}

#[test]
fn bounded_put_probe_checks_every_byte_across_tail_chunks() {
    let result = run(Config {
        rows: 19,
        columns: 3,
        row_bytes: 64,
        chunk_bytes: 1024,
        budget_bytes: 2048,
        depth: 2,
        workers: 2,
        cache_bytes: 2048,
    });
    for round in result["rounds"].as_array().unwrap() {
        assert_eq!(round["verified_bytes"], 19 * 3 * 64);
        assert_eq!(round["chunks"], 4);
        assert!(round["peak_payload_credit"].as_u64().unwrap() <= 2048);
    }
}

#[test]
fn byte_credit_can_limit_probe_before_all_slots_are_used() {
    let result = run(Config {
        rows: 19,
        columns: 3,
        row_bytes: 64,
        chunk_bytes: 1024,
        budget_bytes: 2048,
        depth: 8,
        workers: 2,
        cache_bytes: 2048,
    });
    for round in result["rounds"].as_array().unwrap() {
        assert_eq!(round["verified_bytes"], 19 * 3 * 64);
        assert!(round["peak_payload_credit"].as_u64().unwrap() <= 2048);
    }
}

#[test]
#[ignore = "explicit original Medium PUT snapshot replay; no network or full API timing"]
fn original_medium_put_snapshot() {
    let workers = std::env::var("TQ_PUT_PROBE_WORKERS").map_or(32, |value| value.parse().unwrap());
    let chunk_bytes = std::env::var("TQ_PUT_PROBE_CHUNK_BYTES")
        .map_or(64 * 1024 * 1024, |value| value.parse().unwrap());
    let result = run(Config {
        rows: 4096,
        columns: 15,
        row_bytes: 131072,
        chunk_bytes,
        budget_bytes: 512 * 1024 * 1024,
        depth: 8,
        workers,
        cache_bytes: 256 * 1024 * 1024,
    });
    println!("TQPUTCOPY {result}");
}
