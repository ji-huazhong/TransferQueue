// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

// Lifecycle control only: no payload transfer, API timing or product policy.
use super::*;

struct AbortOnExit<'a>(&'a [StartGate]);
impl Drop for AbortOnExit<'_> {
    fn drop(&mut self) {
        for gate in self.0 {
            gate.abort();
        }
    }
}

#[allow(clippy::arc_with_non_send_sync)] // Channel is created/used/destroyed on its owner.
fn retire_owner(
    mut input: OwnerInput,
    register: bool,
    origin: Instant,
    gates: &[StartGate],
) -> Result<(Value, Vec<OutputAllocation>, Arc<Channel>)> {
    let (channel, setup) = measure(origin, || Channel::open_mode(true).map(Arc::new))?;
    let lengths: Vec<_> = input
        .allocations
        .iter()
        .map(OutputAllocation::len)
        .collect();
    let mut touch = vec![];
    gates[0].wait(Duration::from_secs(120))?;
    for (allocation, grant) in input.allocations.iter().zip(input.write.outputs()) {
        let (pages, mut timing) = measure(origin, || touch_pages(grant, allocation.len()))?;
        timing["pages_written"] = pages.into();
        touch.push(timing);
    }
    let residency = input
        .allocations
        .iter()
        .map(|a| resident(a.address(), a.len()))
        .collect::<Result<Vec<_>>>()?;
    // All conditions release populated pages. This isolates registration/cache
    // effects on retirement; it does not model cold map or actual DMA history.
    gates[1].wait(Duration::from_secs(120))?;
    let mut maps = vec![];
    let mut targets = vec![];
    if register {
        for allocation in input.allocations.drain(..) {
            let (target, timing) = measure(origin, || Target::new(&channel, allocation))?;
            targets.push(target);
            maps.push(timing);
        }
    }
    gates[2].wait(Duration::from_secs(120))?;
    let unmap = if register {
        Some(measure(origin, || targets.iter_mut().try_for_each(Target::unmap))?.1)
    } else {
        None // No registration means no unmap, not a measured zero-cost unmap.
    };
    for mut target in targets {
        input
            .allocations
            .push(target.owner.take().ok_or("missing target allocation")?);
    }
    for (grant, &length) in input.write.outputs().iter().zip(&lengths) {
        for offset in page_offsets(grant.address() as usize, length, page_bytes()) {
            // SAFETY: touch_pages initialized exactly these bytes under this
            // live exclusive grant. No DMA or other writer exists in the probe.
            if unsafe { grant.address().cast::<u8>().add(offset).read() } != 0x5a {
                return Err("retirement sentinel changed".into());
            }
        }
    }
    drop(input.write); // Incomplete output must never be published.
    Ok((
        json!({"column_bytes":lengths, "context_setup":setup,
        "touch":touch, "residency":residency, "maps":maps, "unmap":unmap,
        "sentinels_valid":true}),
        input.allocations,
        channel,
    ))
}

fn sample_retirement(
    rows: usize,
    columns: usize,
    row_bytes: usize,
    owners: usize,
    register: bool,
) -> Result<Value> {
    let origin = Instant::now();
    let ((output, inputs), allocation) =
        measure(origin, || inputs(rows, columns, row_bytes, owners))?;
    let gates: Vec<_> = (0..3).map(|_| StartGate::new(owners)).collect();
    let release_gate = StartGate::new(owners + 1);
    let (records, released, metadata_release, context_closes) =
        thread::scope(|scope| -> Result<_> {
            let _abort = AbortOnExit(&gates);
            let _abort_release = AbortOnExit(std::slice::from_ref(&release_gate));
            let (send, receive) = mpsc::channel();
            let mut threads = vec![];
            for (index, input) in inputs.into_iter().enumerate() {
                let send = send.clone();
                let gates = &gates;
                let release_gate = &release_gate;
                threads.push(scope.spawn(move || -> Result<Value> {
                    let result = catch_unwind(AssertUnwindSafe(|| {
                        retire_owner(input, register, origin, gates)
                    }))
                    .unwrap_or_else(|_| Err("retirement owner panicked".into()));
                    match result {
                        Ok((record, allocations, channel)) => {
                            send.send((index, Ok((record, allocations))))
                                .map_err(|_| "retirement receiver lost")?;
                            drop(send);
                            release_gate.wait(Duration::from_secs(120))?;
                            let (_, close) = measure(origin, || {
                                drop(channel);
                                Ok(())
                            })?;
                            Ok(close)
                        }
                        Err(error) => {
                            for gate in gates {
                                gate.abort();
                            }
                            release_gate.abort();
                            let _ = send.send((index, Err(error.clone())));
                            Err(error)
                        }
                    }
                }));
            }
            drop(send);
            let mut returned = receive
                .into_iter()
                .map(|(index, result)| {
                    result.map(|(record, allocations)| (index, record, allocations))
                })
                .collect::<Result<Vec<_>>>()?;
            if returned.len() != owners
                || Arc::strong_count(&output) != 1
                || output.finish().is_ok()
            {
                return Err("retirement output ownership invalid".into());
            }
            returned.sort_by_key(|(index, _, _)| *index);
            let (_, metadata_release) = measure(origin, || {
                drop(output);
                Ok(())
            })?;
            let mut allocations = vec![];
            let mut records = vec![];
            for (owner, record, values) in returned {
                for (local, value) in values.into_iter().enumerate() {
                    if !value.is_exclusive() {
                        return Err("retirement still has allocation aliases".into());
                    }
                    allocations.push((owner + local * owners, value));
                }
                records.push(record);
            }
            allocations.sort_by_key(|(column, _)| *column);
            if allocations.len() != columns {
                return Err("retirement column missing".into());
            }
            let mut released = vec![];
            for (column, value) in allocations {
                let (_, mut release) = measure(origin, || {
                    drop(value);
                    Ok(())
                })?;
                release["column"] = column.into();
                released.push(release);
            }
            release_gate.wait(Duration::from_secs(120))?;
            let closes = threads
                .into_iter()
                .map(|t| {
                    t.join()
                        .map_err(|_| "retirement close panicked".to_string())?
                })
                .collect::<Result<Vec<_>>>()?;
            Ok((records, released, metadata_release, closes))
        })?;
    Ok(
        json!({"rows":rows,"columns":columns,"row_bytes":row_bytes,"owners":owners,
        "registered":register,"payload_bytes":rows*columns*row_bytes,
        "allocation_and_metadata":allocation,"owners_measurements":records,
        "metadata_release":metadata_release,"column_releases":released,
        "context_closes":context_closes,"sample_wall_ms":origin.elapsed().as_secs_f64()*1e3,
        "unpublished":true,"exclusive_at_release":true}),
    )
}

#[test]
fn retirement_owners_leave_exactly_one_allocation_reference() {
    let (output, inputs) = inputs(3, 5, 17, 2).unwrap();
    let mut held = vec![];
    for input in inputs {
        for (allocation, grant) in input.allocations.iter().zip(input.write.outputs()) {
            touch_pages(grant, allocation.len()).unwrap();
            assert!(!allocation.is_exclusive());
        }
        held.extend(input.allocations);
        drop(input.write);
    }
    assert!(output.finish().is_err());
    assert_eq!(Arc::strong_count(&output), 1);
    drop(output);
    assert_eq!(held.len(), 5);
    assert!(held.iter().all(OutputAllocation::is_exclusive));
}

#[test]
#[ignore = "requires real RC hardware; lifecycle control, no network/API throughput"]
fn host_output_retirement() {
    assert_eq!(
        std::env::var("UCX_REG_NONBLOCK_MEM_TYPES").as_deref(),
        Ok("")
    );
    let cache = std::env::var("UCX_RCACHE_ENABLE").expect("explicit UCP cache setting required");
    assert!(matches!(cache.as_str(), "y" | "n"));
    let register = match std::env::var("TQ_RETIRE_REGISTER").as_deref() {
        Ok("1") => true,
        Ok("0") => false,
        _ => panic!("explicit registration control required"),
    };
    let small = std::env::var("TQ_RETIRE_SMOKE").as_deref() == Ok("1");
    let measurement = if small {
        sample_retirement(8, 5, 8192, 2, register)
    } else {
        sample_retirement(4096, 15, 131072, 8, register)
    }
    .unwrap();
    println!(
        "TQRETIRE {}",
        json!({"schema":"tq.output-retirement.v1",
        "api_measurement":false,"network_measurement":false,"ucp_rcache":cache,
        "host_nonblocking_registration_configured":false,"page_bytes":page_bytes(),
        "smoke":small,"measurement":measurement})
    );
}
