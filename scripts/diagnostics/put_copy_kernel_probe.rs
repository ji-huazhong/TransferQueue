// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

// Same placements, source allocations, bounded output ring and CopyExecutor.
use super::*;
use crate::copy_executor::kernels::Kernel;

fn run_kernels(config: Config) -> serde_json::Value {
    assert!(!config.window_controls && !config.column_controls);
    let total = config
        .rows
        .checked_mul(config.columns)
        .unwrap()
        .checked_mul(config.row_bytes)
        .unwrap();
    assert!(config.row_bytes >= 16 && total <= 16 * 1024usize.pow(3));
    assert!(
        config.chunk_bytes > 0
            && config.chunk_bytes <= config.ring_bytes
            && config.ring_bytes <= 512 * 1024 * 1024
    );
    let initialized = Instant::now();
    let source: Vec<Vec<u8>> = (0..config.columns)
        .map(|column| {
            let mut bytes = vec![0u8; config.rows * config.row_bytes];
            for (row, value) in bytes.chunks_mut(config.row_bytes).enumerate() {
                // Row/column identities plus nonuniform payload catch vector/tail errors.
                for (i, b) in value.iter_mut().enumerate() {
                    *b = ((row * 17 + column * 31 + i / 251 + i) % 251) as u8;
                }
                value[..8].copy_from_slice(&(row as u64).to_le_bytes());
                value[8..16].copy_from_slice(&(column as u64).to_le_bytes());
            }
            bytes
        })
        .collect();
    let client = Client::new(
        "ucx".into(),
        vec!["ucx://127.0.0.1:1".into(), "ucx://127.0.0.1:2".into()],
        8,
        Duration::from_secs(5),
        config.workers,
        8,
        0,
    )
    .unwrap();
    let placements = client.placements(
        &(0..config.rows)
            .map(|r| format!("test_key_{r}"))
            .collect::<Vec<_>>(),
    );
    let mut chunks = prepare(
        &source,
        &placements,
        &config,
        Case {
            name: "routed_rows",
            linear: false,
            runs: false,
            window: false,
            column_tiles: false,
        },
    );
    let mut coverage = vec![false; config.rows * config.columns];
    let mut endpoint_bytes = [0usize; 2];
    for chunk in &chunks {
        for (endpoint, rows) in chunk.groups.iter().enumerate() {
            for &row in rows {
                assert_eq!(placements[row], endpoint);
                for col in chunk.columns.clone() {
                    assert!(!std::mem::replace(
                        &mut coverage[col * config.rows + row],
                        true
                    ));
                    endpoint_bytes[endpoint] += config.row_bytes;
                }
            }
        }
    }
    assert!(coverage.into_iter().all(|x| x));
    client.copies.run(|| ()).unwrap();
    let mut ring: Vec<Vec<u8>> = (0..config.ring_bytes / config.chunk_bytes)
        .map(|_| Vec::with_capacity(config.chunk_bytes))
        .collect();
    let identities: Vec<_> = ring.iter().map(|v| (v.as_ptr(), v.capacity())).collect();
    let ring_bytes: usize = ring.iter().map(Vec::capacity).sum();
    assert!(ring_bytes <= config.ring_bytes);
    let initialize_seconds = initialized.elapsed().as_secs_f64();
    let mut order = Kernel::ALL;
    if config.reverse_cases {
        order.reverse();
    }
    let mut measurements = vec![];
    for round in 1..=3 {
        for (position, kernel) in order.into_iter().enumerate() {
            for chunk in &mut chunks {
                for plan in &mut chunk.plans {
                    plan.kernel = kernel;
                }
            }
            let mut previous = vec![None; ring.len()];
            let mut verified_bytes = 0;
            let mut timings = vec![];
            for (index, chunk) in chunks.iter().enumerate() {
                let slot = index % ring.len();
                if let Some(old) = previous[slot] {
                    let old: &Chunk<'_> = &chunks[old];
                    let length = old.plans.iter().map(CopyPlan::len).sum();
                    // SAFETY: previous joined copy initialized this exact prefix.
                    let bytes = unsafe { std::slice::from_raw_parts(ring[slot].as_ptr(), length) };
                    verified_bytes += validate(bytes, old, &source, config.row_bytes);
                }
                let mut remaining = &mut ring[slot].spare_capacity_mut()[..config.chunk_bytes];
                let destinations = chunk
                    .plans
                    .iter()
                    .map(|p| {
                        let (out, rest) = std::mem::take(&mut remaining).split_at_mut(p.len());
                        remaining = rest;
                        out
                    })
                    .collect();
                let before = usage();
                let start = Instant::now();
                client
                    .copies
                    .copy(destinations, &chunk.plans, false, "probe.copy_kernel")
                    .unwrap();
                let seconds = start.elapsed().as_secs_f64();
                let after = usage();
                timings.push(serde_json::json!({"chunk":index,"bytes":chunk.plans.iter().map(CopyPlan::len).sum::<usize>(),
                    "seconds":seconds,"cpu_seconds":cpu(&after)-cpu(&before),
                    "minor_faults":after.ru_minflt-before.ru_minflt,"major_faults":after.ru_majflt-before.ru_majflt}));
                previous[slot] = Some(index);
            }
            for (slot, old) in previous.into_iter().enumerate() {
                if let Some(index) = old {
                    let chunk = &chunks[index];
                    let length = chunk.plans.iter().map(CopyPlan::len).sum();
                    // SAFETY: final joined copy initialized the occupied prefix.
                    let bytes = unsafe { std::slice::from_raw_parts(ring[slot].as_ptr(), length) };
                    verified_bytes += validate(bytes, chunk, &source, config.row_bytes);
                }
            }
            assert_eq!(verified_bytes, total);
            assert!(
                ring.iter()
                    .zip(&identities)
                    .all(|(v, id)| (v.as_ptr(), v.capacity()) == *id)
            );
            let seconds: f64 = timings.iter().map(|t| t["seconds"].as_f64().unwrap()).sum();
            measurements.push(
                serde_json::json!({"kernel":kernel.name(),"round":round,"position":position,
                "copy_seconds":seconds,"effective_copy_GBps":total as f64 / seconds / 1e9,
                "verified_bytes":verified_bytes,"chunks":timings}),
            );
        }
        order.rotate_left(1);
    }
    client.close();
    serde_json::json!({"schema":"tq.copy-kernel.v1","architecture":"aarch64",
        "api_measurement":false,"network_measurement":false,"source_bytes":total,
        "rows":config.rows,"columns":config.columns,"row_bytes":config.row_bytes,"workers":config.workers,
        "ring_bytes":ring_bytes,"chunk_bytes":config.chunk_bytes,"endpoint_bytes":endpoint_bytes,
        "reverse_cases":config.reverse_cases,"initialize_seconds":initialize_seconds,
        "same_source_and_target_allocations":true,"cell_coverage_verified":true,"measurements":measurements})
}

#[test]
fn kernels_preserve_routed_cells_tail_and_ring_capacity() {
    for reverse_cases in [false, true] {
        let result = run_kernels(Config {
            rows: 19,
            columns: 3,
            row_bytes: 257,
            chunk_bytes: 4096,
            ring_bytes: 8192,
            workers: 2,
            reverse_cases,
            window_controls: false,
            column_controls: false,
        });
        assert_eq!(result["measurements"].as_array().unwrap().len(), 12);
        assert_eq!(result["ring_bytes"], 8192);
    }
}

#[test]
#[ignore = "explicit AArch64 copy-kernel mechanism; not API or RDMA throughput"]
fn original_medium_copy_kernels() {
    assert!(std::env::var_os("TQ_TRACE_FILE").is_none());
    let reverse_cases = std::env::var("TQ_COPY_KERNEL_REVERSE").as_deref() == Ok("1");
    let result = run_kernels(Config {
        rows: 4096,
        columns: 15,
        row_bytes: 131072,
        chunk_bytes: 64 * 1024 * 1024,
        ring_bytes: 512 * 1024 * 1024,
        workers: 32,
        reverse_cases,
        window_controls: false,
        column_controls: false,
    });
    println!("TQCOPYKERNEL {result}");
}
