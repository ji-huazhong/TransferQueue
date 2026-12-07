// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

// Test-only, two-process preparation control. Uses the product allocation,
// Target and export paths; never sends payload or publishes an output.
use super::*;
use std::path::Path;

enum Input {
    Target(OwnerInput),
    Source {
        request: Box<Request>,
        columns: Vec<ColumnReadLease>,
    },
}

fn source_inputs(
    rows: usize,
    columns: usize,
    row_bytes: usize,
    owners: usize,
    slab_rows: usize,
) -> Result<Vec<Input>> {
    if rows == 0 || owners == 0 || owners > columns || slab_rows == 0 || row_bytes == 0 {
        return Err("invalid source preparation dimensions".into());
    }
    let mut leases: Vec<_> = (0..columns)
        .map(|c| ColumnReadLease {
            field: Field {
                name: format!("field-{c}"),
                kind: "tensor".into(),
                dtype: "uint8".into(),
                shapes: crate::row_values::RowValues::Repeated {
                    value: vec![row_bytes],
                    count: rows,
                },
                sizes: crate::row_values::RowValues::Repeated {
                    value: row_bytes,
                    count: rows,
                },
            },
            ranges: vec![],
            payload_bytes: rows * row_bytes,
        })
        .collect();
    // Match the measured range count and bytes. This models canonical slabs,
    // not a replay of PUT history or allocator/registration-cache state.
    let groups: Vec<Vec<usize>> = (0..owners)
        .map(|i| (i..columns).step_by(owners).collect())
        .collect();
    for begin in (0..rows).step_by(slab_rows) {
        let count = slab_rows.min(rows - begin);
        let size = count
            .checked_mul(row_bytes)
            .and_then(|n| n.checked_mul(columns))
            .ok_or("source preparation size overflow")?;
        let slab = Arc::new(vec![0x5au8; size]);
        let mut offset = 0;
        for &column in groups.iter().flatten() {
            for _ in 0..count {
                leases[column].ranges.push(Frame::Shared {
                    owner: Arc::clone(&slab),
                    range: offset..offset + row_bytes,
                });
                offset += row_bytes;
            }
        }
        assert_eq!(offset, size);
    }
    let keys: Vec<_> = (0..rows).map(|row| format!("row-{row}")).collect();
    let mut leases: Vec<_> = leases.into_iter().map(Some).collect();
    groups
        .into_iter()
        .map(|group| {
            let request: Request = serde_json::from_value(json!({
                "version":protocol::VERSION, "op":"get_rma", "keys":keys
            }))
            .map_err(|e| e.to_string())?;
            Ok(Input::Source {
                request: Box::new(request),
                columns: group
                    .into_iter()
                    .map(|c| leases[c].take().unwrap())
                    .collect(),
            })
        })
        .collect()
}

fn marker(directory: &Path, name: &str) -> Result<()> {
    std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(directory.join(name))
        .map(|_| ())
        .map_err(|e| e.to_string())
}

fn await_marker(directory: &Path, name: &str) -> Result<()> {
    let deadline = Instant::now() + Duration::from_secs(120);
    while !directory.join(name).is_file() {
        if Instant::now() >= deadline {
            return Err("preparation storage_index deadline".into());
        }
        thread::sleep(Duration::from_millis(2));
    }
    Ok(())
}

struct AbortGates<'a>(&'a [StartGate]);
impl Drop for AbortGates<'_> {
    fn drop(&mut self) {
        for gate in self.0 {
            gate.abort();
        }
    }
}

#[allow(clippy::arc_with_non_send_sync)] // Owner-local, matching the product Channel contract.
fn prepare_owner(
    input: Input,
    active: bool,
    origin: Instant,
    gates: &[StartGate],
) -> Result<Value> {
    let (channel, setup) = measure(origin, || Channel::open_mode(true).map(Arc::new))?;
    let target_residency = match &input {
        Input::Target(input) => input
            .allocations
            .iter()
            .map(|a| resident(a.address(), a.len()))
            .collect::<Result<Vec<_>>>()?,
        Input::Source { .. } => vec![],
    };
    gates[0].wait(Duration::from_secs(120))?;
    gates[1].wait(Duration::from_secs(120))?;
    let mut targets = vec![];
    let mut source_export = None;
    let mut maps = vec![];
    let mut source_shape = Value::Null;
    let (unmap, prepared) = measure(origin, || {
        match input {
            Input::Target(mut input) => {
                if active {
                    for allocation in input.allocations.drain(..) {
                        let bytes = allocation.len();
                        let (target, mut timing) = measure(origin, || Target::new(&channel, allocation))?;
                        timing["bytes"] = bytes.into();
                        targets.push(target);
                        maps.push(timing);
                    }
                }
                // Keep the exclusive unpublished grants until unmap.
                Ok(Input::Target(input))
            }
            Input::Source { request, columns } => {
                if active {
                    let (lease, descriptor) = export(&channel, &request, &columns.iter().collect::<Vec<_>>(), None)?;
                    source_shape = json!({"regions":descriptor.regions.len(),
                        "registered_bytes":descriptor.regions.iter().map(|r| r.length).sum::<usize>(),
                        "payload_bytes":columns.iter().map(|c| c.payload_bytes).sum::<usize>(),
                        "spans":descriptor.payload.iter().map(Vec::len).sum::<usize>(),
                        "packed_key_bytes":descriptor.regions.iter().map(|r| match &r.key {
                            rmpv::Value::Binary(b) => b.len(), _ => 0 }).sum::<usize>()});
                    source_export = Some(lease);
                }
                Ok(Input::Source { request, columns })
            }
        }
    }).and_then(|(input, timing)| {
        // Export/grants must remain live through the cross-process done barrier.
        gates[2].wait(Duration::from_secs(120))?;
        gates[3].wait(Duration::from_secs(120))?;
        let (_, unmap) = measure(origin, || {
            targets.iter_mut().try_for_each(Target::unmap)?;
            drop(source_export.take()); // Never published: no peer or DMA exists.
            Ok(())
        })?;
        if let Input::Source { columns, .. } = &input {
            for column in columns {
                for frame in &column.ranges {
                    let Frame::Shared { owner, range } = frame else { unreachable!() };
                    if owner[range.clone()].iter().any(|&byte| byte != 0x5a) {
                        return Err("source bytes changed during registration".into());
                    }
                }
            }
        }
        drop(targets);
        drop(input);
        gates[4].wait(Duration::from_secs(120))?;
        gates[5].wait(Duration::from_secs(120))?;
        Ok((unmap, timing))
    })?;
    // Channel destruction happens on its creator thread, after output release.
    Ok(
        json!({"context_setup":setup,"active":active,"prepare":prepared,"unmap":unmap,
        "target_maps":maps,"target_residency_before":target_residency,
        "source_shape":source_shape,"source_values_valid":true}),
    )
}

fn execute(
    role: &str,
    active: bool,
    directory: &Path,
    dimensions: (usize, usize, usize, usize, usize),
) -> Result<Value> {
    let (rows, columns, row_bytes, owners, slab_rows) = dimensions;
    let origin = Instant::now();
    let mut clock: libc::timespec = unsafe { std::mem::zeroed() };
    if unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut clock) } != 0 {
        return Err("monotonic clock unavailable".into());
    }
    let origin_ms = clock.tv_sec as f64 * 1e3 + clock.tv_nsec as f64 / 1e6;
    let ((output, inputs), allocation) = measure(origin, || match role {
        "target" => inputs(rows, columns, row_bytes, owners)
            .map(|(out, ins)| (Some(out), ins.into_iter().map(Input::Target).collect())),
        "source" => {
            source_inputs(rows / 2, columns, row_bytes, owners, slab_rows).map(|ins| (None, ins))
        }
        _ => Err("invalid preparation process role".into()),
    })?;
    let gates: Vec<_> = (0..6).map(|_| StartGate::new(owners + 1)).collect();
    let records = thread::scope(|scope| -> Result<Vec<Value>> {
        let abort = AbortGates(&gates);
        let mut threads = vec![];
        for input in inputs {
            let gates = &gates;
            threads.push(scope.spawn(move || {
                let result = catch_unwind(AssertUnwindSafe(|| {
                    prepare_owner(input, active, origin, gates)
                }))
                .unwrap_or_else(|_| Err("preparation owner panicked".into()));
                if result.is_err() {
                    for gate in gates {
                        gate.abort();
                    }
                }
                result
            }));
        }
        gates[0].wait(Duration::from_secs(120))?;
        marker(directory, &format!("{role}-ready"))?;
        await_marker(directory, "go")?;
        gates[1].wait(Duration::from_secs(120))?;
        gates[2].wait(Duration::from_secs(120))?;
        marker(directory, &format!("{role}-done"))?;
        await_marker(directory, "release")?;
        gates[3].wait(Duration::from_secs(120))?;
        gates[4].wait(Duration::from_secs(120))?;
        if let Some(output) = output {
            if output.finish().is_ok() || !output.has_exclusive_allocations() {
                return Err("uninitialized output was published or retained".into());
            }
            drop(output); // All maps/grants gone; owner contexts are still live.
        }
        gates[5].wait(Duration::from_secs(120))?;
        let result = threads
            .into_iter()
            .map(|t| {
                t.join()
                    .map_err(|_| "preparation join failed".to_string())?
            })
            .collect();
        drop(abort);
        result
    })?;
    Ok(
        json!({"role":role,"active":active,"origin_monotonic_ms":origin_ms,
        "rows":rows,"columns":columns,"row_bytes":row_bytes,"owners":owners,"slab_rows":slab_rows,
        "allocation":allocation,"measurements":records,"unpublished":true,
        "api_measurement":false,"network_measurement":false}),
    )
}

#[test]
fn source_model_covers_exact_bytes_and_shares_slabs_between_owners() {
    let inputs = source_inputs(5, 5, 7, 3, 2).unwrap();
    let mut allocations = BTreeMap::new();
    let mut bytes = 0;
    for input in inputs {
        let Input::Source { columns, .. } = input else {
            unreachable!()
        };
        for column in columns {
            assert_eq!(column.ranges.len(), 5);
            for frame in column.ranges {
                let Frame::Shared { owner, range } = frame else {
                    unreachable!()
                };
                assert!(owner[range.clone()].iter().all(|&b| b == 0x5a));
                bytes += range.len();
                allocations
                    .entry(Arc::as_ptr(&owner) as usize)
                    .or_insert((owner, vec![]))
                    .1
                    .push(range);
            }
        }
    }
    assert_eq!(bytes, 5 * 5 * 7);
    assert_eq!(allocations.len(), 3);
    for (_, (owner, ranges)) in allocations {
        assert_eq!(contiguous_ranges(ranges), vec![0..owner.len()]);
    }
}

#[test]
#[ignore = "requires storage_index and real RC; concurrent source/target preparation, not API throughput"]
fn host_registration_contention() {
    assert_eq!(
        std::env::var("UCX_REG_NONBLOCK_MEM_TYPES").as_deref(),
        Ok("")
    );
    let role = std::env::var("TQ_REG_CONTENTION_ROLE").unwrap();
    let active = match std::env::var("TQ_REG_CONTENTION_ACTIVE").unwrap().as_str() {
        "1" => true,
        "0" => false,
        _ => panic!("invalid active flag"),
    };
    let directory = std::env::var("TQ_REG_CONTENTION_DIR").unwrap();
    // Fixed diagnostic dimensions model the observed Medium shape only.
    // Small development control never contributes physical performance evidence.
    let small = std::env::var("TQ_REG_CONTENTION_SMALL").as_deref() == Ok("1");
    let dimensions = if small {
        (10, 5, 4097, 3, 2)
    } else {
        (4096, 15, 131072, 8, 17)
    };
    let result = execute(&role, active, Path::new(&directory), dimensions).unwrap();
    println!("TQREGPAIR {}", result);
}
