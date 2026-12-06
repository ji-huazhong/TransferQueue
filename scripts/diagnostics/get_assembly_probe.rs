// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

// CPU-only screening of ordinary Medium result assembly. No transport or API rate.
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

#[derive(Clone, Copy, Debug)]
enum Preparation {
    Demand,
    HugePageAdvice,
    PopulateWrite,
}

fn usage() -> libc::rusage {
    let mut value = std::mem::MaybeUninit::uninit();
    assert_eq!(
        unsafe { libc::getrusage(libc::RUSAGE_SELF, value.as_mut_ptr()) },
        0
    );
    unsafe { value.assume_init() }
}

fn cpu_seconds(value: libc::timeval) -> f64 {
    value.tv_sec as f64 + value.tv_usec as f64 / 1e6
}

fn assembly(preparation: Preparation) {
    const ROWS: usize = 4096;
    const FIELDS: usize = 15;
    const UNITS: usize = 16;
    const WORKERS: usize = 8;
    const ROW_BYTES: usize = 32768 * 4;
    let keys: Vec<_> = (0..ROWS).map(|row| row.to_string()).collect();
    let fields: Vec<_> = (0..FIELDS)
        .map(|column| Field {
            name: format!("field_{column}"),
            kind: "tensor".into(),
            dtype: "float32".into(),
            shapes: vec![vec![ROW_BYTES / 4]; ROWS].into(),
            sizes: vec![ROW_BYTES; ROWS].into(),
        })
        .collect();
    let rows: Vec<Vec<usize>> = (0..UNITS)
        .map(|unit| (unit..ROWS).step_by(UNITS).collect())
        .collect();
    let sources: Vec<Vec<Vec<u8>>> = rows
        .iter()
        .enumerate()
        .map(|(unit, rows)| {
            (0..FIELDS)
                .map(|column| vec![(unit + column) as u8; rows.len() * ROW_BYTES])
                .collect()
        })
        .collect();
    let responses: Vec<_> = rows
        .iter()
        .map(|rows| Response {
            keys: rows.iter().map(|&row| keys[row].clone()).collect(),
            fields: fields
                .iter()
                .cloned()
                .map(|mut field| {
                    field.shapes = vec![vec![ROW_BYTES / 4]; rows.len()].into();
                    field.sizes = vec![ROW_BYTES; rows.len()].into();
                    field
                })
                .collect(),
            ..Default::default()
        })
        .collect();
    let copies = CopyExecutor::new(WORKERS).unwrap();
    for round in 1..=4 {
        let before = usage();
        let start = Instant::now();
        let output = Arc::new(
            BatchOutput::mapped(
                keys.clone(),
                fields.clone(),
                (0..UNITS)
                    .map(|unit| (unit * ROWS / UNITS, (unit + 1) * ROWS / UNITS))
                    .collect(),
                Some(rows.iter().flatten().copied().collect()),
            )
            .unwrap(),
        );
        let allocated = start.elapsed().as_secs_f64();
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
        let mut advice_errors = Vec::new();
        for column in &output.columns {
            if matches!(preparation, Preparation::Demand) {
                break;
            }
            let begin = column.pointer.as_ptr() as usize;
            let left = begin.div_ceil(page) * page;
            let right = (begin + ROWS * ROW_BYTES) / page * page;
            let advice = match preparation {
                Preparation::HugePageAdvice => libc::MADV_HUGEPAGE,
                Preparation::PopulateWrite => libc::MADV_POPULATE_WRITE,
                Preparation::Demand => unreachable!(),
            };
            // Only complete pages of a private unpublished output are advised.
            // No user input, allocator-wide policy or live DMA is affected.
            if unsafe { libc::madvise(left as *mut libc::c_void, right - left, advice) } != 0 {
                advice_errors.push(std::io::Error::last_os_error().raw_os_error());
            }
        }
        let prepared = start.elapsed().as_secs_f64();
        let next = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..WORKERS {
                scope.spawn(|| {
                    loop {
                        let unit = next.fetch_add(1, Ordering::Relaxed);
                        if unit >= UNITS {
                            break;
                        }
                        let grant = output.begin(unit, &responses[unit].keys).unwrap();
                        let response = Response {
                            keys: responses[unit].keys.clone(),
                            fields: responses[unit].fields.clone(),
                            ..Default::default()
                        };
                        let reply = (
                            (0..rows[unit].len()).collect(),
                            response,
                            sources[unit].iter().map(Vec::as_slice).collect::<Vec<_>>(),
                        );
                        grant.write(&[reply], &copies).unwrap();
                    }
                });
            }
        });
        let columns = output.finish().unwrap();
        let copied = start.elapsed().as_secs_f64();
        let copy_usage = usage();
        for (column, bytes) in columns.iter().enumerate() {
            for row in 0..ROWS {
                assert_eq!(bytes[row * ROW_BYTES], (row % UNITS + column) as u8);
                assert_eq!(
                    bytes[(row + 1) * ROW_BYTES - 1],
                    (row % UNITS + column) as u8
                );
            }
        }
        let release_usage = usage();
        let release_start = Instant::now();
        drop(columns);
        drop(output);
        let release = release_start.elapsed().as_secs_f64();
        let after = usage();
        println!(
            "{}",
            serde_json::json!({
                "mode":format!("{preparation:?}"), "round":round,
                "payload_bytes":ROWS * ROW_BYTES * FIELDS, "storage_units":UNITS, "copy_workers":WORKERS,
                "allocation_seconds":allocated, "preparation_seconds":prepared-allocated,
                "copy_seconds":copied-prepared, "release_seconds":release,
                "total_seconds":copied+release, "advice_errors":advice_errors,
                "minor_faults":copy_usage.ru_minflt-before.ru_minflt+after.ru_minflt-release_usage.ru_minflt,
                "major_faults":copy_usage.ru_majflt-before.ru_majflt+after.ru_majflt-release_usage.ru_majflt,
                "user_seconds":cpu_seconds(copy_usage.ru_utime)-cpu_seconds(before.ru_utime)+cpu_seconds(after.ru_utime)-cpu_seconds(release_usage.ru_utime),
                "system_seconds":cpu_seconds(copy_usage.ru_stime)-cpu_seconds(before.ru_stime)+cpu_seconds(after.ru_stime)-cpu_seconds(release_usage.ru_stime),
                "process_peak_rss_bytes":after.ru_maxrss as u64 * 1024,
                "scope":"CPU allocation, optional private-page preparation, production WriteGrant/CopyExecutor, release; no network or public API"
            })
        );
    }
}

#[test]
#[ignore = "allocates a full ordinary Medium working set; CPU diagnostic only"]
fn assembly_demand_pages() {
    assembly(Preparation::Demand);
}

#[test]
#[ignore = "private-output advice experiment; not a product policy"]
fn assembly_hugepage_advice() {
    assembly(Preparation::HugePageAdvice);
}

#[test]
#[ignore = "private-output prefault experiment; not a product policy"]
fn assembly_populate_write() {
    assembly(Preparation::PopulateWrite);
}

fn receive_preparation(reuse: bool, units: usize) {
    let rows = 4096 / units;
    let row_bytes = 32768 * 4;
    let keys: Vec<_> = (0..rows).map(|row| row.to_string()).collect();
    let fields: Vec<_> = (0..15)
        .map(|column| Field {
            name: column.to_string(),
            kind: "tensor".into(),
            dtype: "float32".into(),
            shapes: crate::row_values::RowValues::Repeated {
                value: vec![32768],
                count: rows,
            },
            sizes: crate::row_values::RowValues::Repeated {
                value: row_bytes,
                count: rows,
            },
        })
        .collect();
    let pool = Arc::new(BufferPool::new("test.receive_pool", 256 * 1024 * 1024));
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
    for round in 1..=4 {
        let next = AtomicUsize::new(0);
        let before = usage();
        let start = Instant::now();
        std::thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| {
                    loop {
                        let index = next.fetch_add(1, Ordering::Relaxed);
                        if index >= units * 8 {
                            break;
                        }
                        let first = (index % 8) * 2;
                        let count = 2.min(fields.len() - first);
                        let output = BatchOutput::receive(
                            keys.clone(),
                            fields[first..first + count].to_vec(),
                            reuse.then_some(&pool),
                        )
                        .unwrap();
                        for column in &output.columns {
                            for offset in (0..rows * row_bytes).step_by(page) {
                                // Private unpublished storage has no writers or readers.
                                // Touch one byte per page; no initialized result is exposed.
                                unsafe {
                                    column
                                        .pointer
                                        .as_ptr()
                                        .add(offset)
                                        .write(MaybeUninit::new(1))
                                };
                            }
                        }
                        drop(output);
                    }
                });
            }
        });
        let elapsed = start.elapsed().as_secs_f64();
        let after = usage();
        println!(
            "{}",
            serde_json::json!({
                "reuse":reuse, "storage_units":units, "workers":8, "round":round,
                "logical_bytes":4096 * row_bytes * 15, "cache_capacity_bytes":256 * 1024 * 1024,
                "seconds":elapsed, "minor_faults":after.ru_minflt-before.ru_minflt,
                "system_seconds":cpu_seconds(after.ru_stime)-cpu_seconds(before.ru_stime),
                "scope":"receive allocation, CPU first touch and release; no registration, payload copy, network or public API"
            })
        );
    }
}

#[test]
#[ignore = "explicit receive allocation/first-touch screening"]
fn receive_uncached_16() {
    receive_preparation(false, 16);
}

#[test]
#[ignore = "explicit receive allocation/first-touch screening"]
fn receive_pooled_16() {
    receive_preparation(true, 16);
}

#[test]
#[ignore = "explicit receive allocation/first-touch screening"]
fn receive_uncached_8() {
    receive_preparation(false, 8);
}

#[test]
#[ignore = "explicit receive allocation/first-touch screening"]
fn receive_pooled_8() {
    receive_preparation(true, 8);
}
