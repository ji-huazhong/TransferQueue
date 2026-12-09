// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

// Mechanism control only: original source bytes, fixed output ring, real CPU pool.
use super::*;
use crate::copy_executor::CopyExecutor;
use std::{mem::MaybeUninit, ops::Range};

#[cfg(target_arch = "aarch64")]
mod kernel_control {
    include!("put_copy_kernel_probe.rs");
}

struct Config {
    rows: usize,
    columns: usize,
    row_bytes: usize,
    chunk_bytes: usize,
    ring_bytes: usize,
    workers: usize,
    reverse_cases: bool,
    window_controls: bool,
    column_controls: bool,
}

#[derive(Clone, Copy)]
struct Case {
    name: &'static str,
    linear: bool,
    runs: bool,
    window: bool,
    column_tiles: bool,
}

fn cases(reverse: bool, window: bool, columns: bool) -> Vec<Case> {
    assert!(!(window && columns));
    let mut values = if columns {
        vec![
            Case { name: "row_tiles", linear: false, runs: false, window: false, column_tiles: false },
            Case { name: "column_tiles", linear: false, runs: false, window: false, column_tiles: true },
        ]
    } else if window {
        vec![
            Case {
                name: "routed_serial",
                linear: false,
                runs: false,
                window: false,
                column_tiles: false,
            },
            Case {
                name: "routed_window",
                linear: false,
                runs: false,
                window: true,
                column_tiles: false,
            },
        ]
    } else {
        vec![
            Case {
                name: "routed_rows",
                linear: false,
                runs: false,
                window: false,
                column_tiles: false,
            },
            Case {
                name: "routed_runs",
                linear: false,
                runs: true,
                window: false,
                column_tiles: false,
            },
            Case {
                name: "linear_rows",
                linear: true,
                runs: false,
                window: false,
                column_tiles: false,
            },
            Case {
                name: "linear_runs",
                linear: true,
                runs: true,
                window: false,
                column_tiles: false,
            },
        ]
    };
    if reverse {
        values.reverse();
    }
    values
}

struct Chunk<'a> {
    rows: Range<usize>,
    columns: Range<usize>,
    groups: Vec<Vec<usize>>,
    plans: Vec<CopyPlan<'a>>,
}

fn prepare<'a>(
    source: &'a [Vec<u8>],
    placements: &[usize],
    config: &Config,
    case: Case,
) -> Vec<Chunk<'a>> {
    let columns_per_chunk = if case.column_tiles { 1 } else { config.columns };
    let rows_per_chunk = config.chunk_bytes / (columns_per_chunk * config.row_bytes);
    assert!(rows_per_chunk > 0);
    (0..config.columns).step_by(columns_per_chunk).flat_map(|column| {
      let columns = column..(column + columns_per_chunk).min(config.columns);
      (0..config.rows).step_by(rows_per_chunk).map(move |start| {
            let rows = start..(start + rows_per_chunk).min(config.rows);
            let mut groups = vec![vec![], vec![]];
            for row in rows.clone() {
                groups[placements[row]].push(row);
            }
            if case.linear {
                // Same peer byte counts and source coverage, deliberately different
                // routing layout. Never report this control as valid product routing.
                let middle = rows.start + groups[0].len();
                groups = vec![(rows.start..middle).collect(), (middle..rows.end).collect()];
            }
            let plans = groups
                .iter()
                .map(|positions| {
                    let mut ranges: Vec<Range<usize>> = vec![];
                    for &row in positions {
                        if case.runs
                            && let Some(last) = ranges.last_mut()
                            && last.end == row
                        {
                            last.end += 1;
                        } else {
                            ranges.push(row..row + 1);
                        }
                    }
                    // Coalesce only offsets of this same known source allocation. Raw
                    // address adjacency cannot prove two arbitrary slices may be joined.
                    CopyPlan::new(
                        source[columns.clone()]
                            .iter()
                            .flat_map(|column| {
                                ranges.iter().map(|r| {
                                    &column[r.start * config.row_bytes..r.end * config.row_bytes]
                                })
                            })
                            .collect(),
                    )
                    .unwrap()
                })
                .collect();
            Chunk {
                rows,
                columns: columns.clone(),
                groups,
                plans,
            }
        })})
        .collect()
}

fn usage() -> libc::rusage {
    let mut value = std::mem::MaybeUninit::uninit();
    // SAFETY: a successful getrusage initializes the whole structure.
    assert_eq!(
        unsafe { libc::getrusage(libc::RUSAGE_SELF, value.as_mut_ptr()) },
        0
    );
    unsafe { value.assume_init() }
}

fn cpu(value: &libc::rusage) -> f64 {
    let seconds = |v: libc::timeval| v.tv_sec as f64 + v.tv_usec as f64 * 1e-6;
    seconds(value.ru_utime) + seconds(value.ru_stime)
}

fn validate(bytes: &[u8], chunk: &Chunk<'_>, source: &[Vec<u8>], row_bytes: usize) -> usize {
    let mut offset = 0;
    let mut seen = vec![false; chunk.rows.len()];
    for positions in &chunk.groups {
        for &row in positions {
            assert!(!seen[row - chunk.rows.start]);
            seen[row - chunk.rows.start] = true;
        }
        for column in &source[chunk.columns.clone()] {
            for &row in positions {
                assert_eq!(
                    &bytes[offset..offset + row_bytes],
                    &column[row * row_bytes..(row + 1) * row_bytes]
                );
                offset += row_bytes;
            }
        }
    }
    assert!(seen.into_iter().all(|v| v));
    assert_eq!(offset, bytes.len());
    offset
}

// Both controls validate after a complete window and before its next reuse.
// Only the CopyExecutor call boundary differs: per chunk or per window. The
// wider call retains every borrow until join and never publishes partial data.
fn window_round(
    config: &Config,
    chunks: &[Chunk<'_>],
    source: &[Vec<u8>],
    ring: &mut [Vec<u8>],
    copies: &CopyExecutor,
    window: bool,
    round: usize,
) -> serde_json::Value {
    let mut waves = vec![];
    let mut verified_bytes = 0;
    for (index, chunks) in chunks.chunks(ring.len()).enumerate() {
        // Plans and exclusive destination borrows are prepared outside timing
        // for both controls. No payload copies or extra output allocations.
        let plans: Vec<_> = chunks
            .iter()
            .flat_map(|c| &c.plans)
            .map(|p| CopyPlan::new(p.pieces().to_vec()).unwrap())
            .collect();
        let mut destinations = vec![];
        for (slot, chunk) in ring.iter_mut().zip(chunks) {
            let mut remaining = slot.spare_capacity_mut();
            for plan in &chunk.plans {
                let (out, rest) = remaining.split_at_mut(plan.len());
                destinations.push(out);
                remaining = rest;
            }
        }
        let byte_count: usize = plans.iter().map(CopyPlan::len).sum();
        let before = usage();
        let start = Instant::now();
        let calls = if window {
            copies
                .copy(destinations, &plans, false, "probe.put_copy_window")
                .unwrap();
            1
        } else {
            let mut destinations = destinations.into_iter();
            let mut offset = 0;
            for chunk in chunks {
                let count = chunk.plans.len();
                copies
                    .copy(
                        destinations.by_ref().take(count).collect(),
                        &plans[offset..offset + count],
                        false,
                        "probe.put_copy_window",
                    )
                    .unwrap();
                offset += count;
            }
            assert!(destinations.next().is_none());
            chunks.len()
        };
        let seconds = start.elapsed().as_secs_f64();
        let after = usage();
        for (slot, chunk) in ring.iter().zip(chunks) {
            let length = chunk.plans.iter().map(CopyPlan::len).sum();
            // SAFETY: every copy succeeded and its scoped jobs joined. Only
            // the initialized prefix is exposed, including the partial tail.
            let bytes = unsafe { std::slice::from_raw_parts(slot.as_ptr(), length) };
            verified_bytes += validate(bytes, chunk, source, config.row_bytes);
        }
        waves.push(serde_json::json!({"wave":index,"chunks":chunks.len(),"calls":calls,
            "bytes":byte_count,"seconds":seconds,"cpu_seconds":cpu(&after)-cpu(&before),
            "minor_faults":after.ru_minflt-before.ru_minflt,"major_faults":after.ru_majflt-before.ru_majflt}));
    }
    let seconds: f64 = waves.iter().map(|v| v["seconds"].as_f64().unwrap()).sum();
    assert_eq!(
        verified_bytes,
        config.rows * config.columns * config.row_bytes
    );
    serde_json::json!({"round":round,"verified_bytes":verified_bytes,"copy_seconds":seconds,
        "effective_copy_GBps":verified_bytes as f64 / seconds / 1e9,
        "cpu_seconds":waves.iter().map(|v| v["cpu_seconds"].as_f64().unwrap()).sum::<f64>(),"waves":waves})
}

fn run(config: Config) -> serde_json::Value {
    let total = config
        .rows
        .checked_mul(config.columns)
        .unwrap()
        .checked_mul(config.row_bytes)
        .unwrap();
    assert!(config.rows > 0 && config.columns > 0 && config.row_bytes >= 16);
    assert!(total <= 16 * 1024usize.pow(3));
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
                value.fill(((row * 17 + column * 31) % 251) as u8);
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
            .map(|row| format!("test_key_{row}"))
            .collect::<Vec<_>>(),
    );
    client.copies.run(|| ()).unwrap();
    let mut ring: Vec<Vec<u8>> = (0..(config.ring_bytes / config.chunk_bytes))
        .map(|_| Vec::with_capacity(config.chunk_bytes))
        .collect();
    let ring_capacity: usize = ring.iter().map(Vec::capacity).sum();
    assert!(ring_capacity <= config.ring_bytes);
    // Addresses never leave the process or enter the receipt. Compare locally
    // to prove every variant reuses exactly these target allocations.
    let identity: Vec<_> = ring.iter().map(|b| (b.as_ptr(), b.capacity())).collect();
    let initialize_seconds = initialized.elapsed().as_secs_f64();
    let mut measurements = vec![];
    for case in cases(config.reverse_cases, config.window_controls, config.column_controls) {
        let preparing = Instant::now();
        let chunks = prepare(&source, &placements, &config, case);
        let preparation_seconds = preparing.elapsed().as_secs_f64();
        // Prove exact cell coverage and unchanged placement independently of
        // payload equality: duplicate cells must not hide missing cells.
        let mut coverage = vec![false; config.rows * config.columns];
        let mut endpoint_bytes = [0usize; 2];
        for chunk in &chunks {
            for (endpoint, rows) in chunk.groups.iter().enumerate() {
                for &row in rows {
                    if !case.linear { assert_eq!(placements[row], endpoint); }
                    for column in chunk.columns.clone() {
                        let cell = column * config.rows + row;
                        assert!(!std::mem::replace(&mut coverage[cell], true));
                        endpoint_bytes[endpoint] += config.row_bytes;
                    }
                }
            }
        }
        assert!(coverage.into_iter().all(|v| v));
        let pieces: usize = chunks
            .iter()
            .flat_map(|c| &c.plans)
            .map(|p| p.pieces().len())
            .sum();
        let mut rounds = vec![];
        for round in 1..=if config.column_controls { 3 } else { 2 } {
            if config.window_controls {
                rounds.push(window_round(
                    &config,
                    &chunks,
                    &source,
                    &mut ring,
                    &client.copies,
                    case.window,
                    round,
                ));
                assert!(
                    ring.iter()
                        .zip(&identity)
                        .all(|(b, id)| (b.as_ptr(), b.capacity()) == *id)
                );
                continue;
            }
            let mut previous = vec![None; ring.len()];
            let mut timings = vec![];
            let mut verified_bytes = 0;
            for (index, chunk) in chunks.iter().enumerate() {
                let slot = index % ring.len();
                if let Some(old) = previous[slot] {
                    let old: &Chunk<'_> = &chunks[old];
                    let length = old.plans.iter().map(CopyPlan::len).sum();
                    // SAFETY: the previous successful copy initialized exactly
                    // this prefix; it is checked before that slot is overwritten.
                    let bytes = unsafe { std::slice::from_raw_parts(ring[slot].as_ptr(), length) };
                    verified_bytes += validate(bytes, old, &source, config.row_bytes);
                }
                let target = &mut ring[slot].spare_capacity_mut()[..config.chunk_bytes];
                let mut remaining = target;
                let destinations: Vec<&mut [MaybeUninit<u8>]> = chunk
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
                    .copy(destinations, &chunk.plans, false, "probe.put_copy_layout")
                    .unwrap();
                let seconds = start.elapsed().as_secs_f64();
                let after = usage();
                timings.push(serde_json::json!({"chunk": index, "bytes":chunk.plans.iter().map(CopyPlan::len).sum::<usize>(),
                    "seconds":seconds,"cpu_seconds":cpu(&after)-cpu(&before),
                    "minor_faults":after.ru_minflt-before.ru_minflt,"major_faults":after.ru_majflt-before.ru_majflt}));
                previous[slot] = Some(index);
            }
            for (slot, previous) in previous.into_iter().enumerate() {
                if let Some(index) = previous {
                    let chunk = &chunks[index];
                    let length = chunk.plans.iter().map(CopyPlan::len).sum();
                    // SAFETY: this is the last successful copy for this slot.
                    let bytes = unsafe { std::slice::from_raw_parts(ring[slot].as_ptr(), length) };
                    verified_bytes += validate(bytes, chunk, &source, config.row_bytes);
                }
            }
            assert_eq!(verified_bytes, total);
            assert!(
                ring.iter()
                    .zip(&identity)
                    .all(|(b, id)| (b.as_ptr(), b.capacity()) == *id)
            );
            let seconds: f64 = timings.iter().map(|v| v["seconds"].as_f64().unwrap()).sum();
            rounds.push(serde_json::json!({"round":round,"verified_bytes":verified_bytes,
                "copy_seconds":seconds,"effective_copy_GBps":total as f64 / seconds / 1e9,
                "cpu_seconds":timings.iter().map(|v| v["cpu_seconds"].as_f64().unwrap()).sum::<f64>(),"chunks":timings}));
        }
        let per_field_slabs: Vec<_> = (0..config.columns).map(|column| {
            chunks.iter().filter(|c| c.columns.contains(&column)).count()
        }).collect();
        measurements.push(serde_json::json!({"case":case.name,"pieces":pieces,"preparation_seconds":preparation_seconds,"rounds":rounds,
            "chunks":chunks.len(),"endpoint_bytes":endpoint_bytes,"per_field_slabs":per_field_slabs,
            "cell_coverage_verified":true,"product_atomicity_verified":false}));
    }
    client.close();
    let schema = if config.column_controls {
        "tq.put-column-tiles.v1"
    } else if config.window_controls {
        "tq.put-copy-window.v1"
    } else {
        "tq.put-copy-layout.v1"
    };
    serde_json::json!({"schema":schema,"api_measurement":false,"source_bytes":total,
        "rows":config.rows,"columns":config.columns,"row_bytes":config.row_bytes,"workers":config.workers,
        "chunk_bytes":config.chunk_bytes,"ring_bytes":ring_capacity,"reverse_cases":config.reverse_cases,
        "same_source_and_target_allocations":true,"initialize_seconds":initialize_seconds,"measurements":measurements})
}

#[test]
fn layout_controls_verify_tail_rows_and_reuse_bounded_outputs() {
    for reverse_cases in [false, true] {
        let value = run(Config {
            rows: 19,
            columns: 3,
            row_bytes: 64,
            chunk_bytes: 1024,
            ring_bytes: 2048,
            workers: 2,
            reverse_cases,
            window_controls: false,
            column_controls: false,
        });
        assert_eq!(value["ring_bytes"], 2048);
        for m in value["measurements"].as_array().unwrap() {
            for r in m["rounds"].as_array().unwrap() {
                assert_eq!(r["verified_bytes"], 19 * 3 * 64);
                assert_eq!(r["chunks"].as_array().unwrap().len(), 4);
            }
        }
    }
}

#[test]
#[ignore = "explicit full-size layout control; not product routing or API performance"]
fn original_medium_copy_layout() {
    let workers = std::env::var("TQ_PUT_LAYOUT_WORKERS").map_or(16, |s| s.parse().unwrap());
    let reverse_cases = std::env::var("TQ_PUT_LAYOUT_REVERSE").as_deref() == Ok("1");
    let result = run(Config {
        rows: 4096,
        columns: 15,
        row_bytes: 131072,
        chunk_bytes: 64 * 1024 * 1024,
        ring_bytes: 512 * 1024 * 1024,
        workers,
        reverse_cases,
        window_controls: false,
        column_controls: false,
    });
    println!("TQPUTLAYOUT {result}");
}

#[test]
fn window_controls_verify_partial_window_and_identical_routing() {
    for reverse_cases in [false, true] {
        for rows in [1, 19, 31] {
            let value = run(Config {
                rows,
                columns: 3,
                row_bytes: 64,
                chunk_bytes: 1024,
                ring_bytes: 3072,
                workers: 2,
                reverse_cases,
                window_controls: true,
                column_controls: false,
            });
            let chunks = rows.div_ceil(5);
            for case in value["measurements"].as_array().unwrap() {
                assert_eq!(case["pieces"], rows * 3);
                for round in case["rounds"].as_array().unwrap() {
                    assert_eq!(round["verified_bytes"], rows * 3 * 64);
                    let waves = round["waves"].as_array().unwrap();
                    assert_eq!(waves.len(), chunks.div_ceil(3));
                    let calls: u64 = waves.iter().map(|w| w["calls"].as_u64().unwrap()).sum();
                    assert_eq!(
                        calls as usize,
                        if case["case"] == "routed_window" {
                            waves.len()
                        } else {
                            chunks
                        }
                    );
                }
            }
        }
    }
}

#[test]
#[ignore = "explicit fixed-capacity copy scheduling control; not API performance"]
fn original_medium_copy_window() {
    let workers = std::env::var("TQ_PUT_WINDOW_WORKERS").map_or(32, |s| s.parse().unwrap());
    let reverse_cases = std::env::var("TQ_PUT_WINDOW_REVERSE").as_deref() == Ok("1");
    let result = run(Config {
        rows: 4096,
        columns: 15,
        row_bytes: 131072,
        chunk_bytes: 64 * 1024 * 1024,
        ring_bytes: 512 * 1024 * 1024,
        workers,
        reverse_cases,
        window_controls: true,
        column_controls: false,
    });
    println!("TQPUTWINDOW {result}");
}

#[test]
fn column_tiles_preserve_cells_routes_tail_and_capacity() {
    for reverse_cases in [false, true] {
        for (rows, columns) in [(1, 1), (19, 3), (31, 5)] {
            let value = run(Config {
                rows, columns, row_bytes: 64, chunk_bytes: 1024,
                ring_bytes: 3072, workers: 2, reverse_cases,
                window_controls: false, column_controls: true,
            });
            let cases = value["measurements"].as_array().unwrap();
            assert_eq!(cases[0]["endpoint_bytes"], cases[1]["endpoint_bytes"]);
            for case in cases {
                assert_eq!(case["pieces"], rows * columns);
                assert_eq!(case["cell_coverage_verified"], true);
                assert_eq!(case["product_atomicity_verified"], false);
                let chunks = if case["case"] == "column_tiles" {
                    columns * rows.div_ceil(16)
                } else { rows.div_ceil(16 / columns) };
                for round in case["rounds"].as_array().unwrap() {
                    assert_eq!(round["verified_bytes"], rows * columns * 64);
                    assert_eq!(round["chunks"].as_array().unwrap().len(), chunks);
                }
            }
        }
    }
}

#[test]
#[ignore = "explicit column-layout mechanism; not product PUT or atomicity validation"]
fn original_medium_column_tiles() {
    let workers = std::env::var("TQ_PUT_COLUMN_WORKERS").map_or(32, |s| s.parse().unwrap());
    let reverse_cases = std::env::var("TQ_PUT_COLUMN_REVERSE").as_deref() == Ok("1");
    let result = run(Config {
        rows: 4096, columns: 15, row_bytes: 131072,
        chunk_bytes: 64 * 1024 * 1024, ring_bytes: 512 * 1024 * 1024,
        workers, reverse_cases, window_controls: false, column_controls: true,
    });
    println!("TQPUTCOLUMN {result}");
}
