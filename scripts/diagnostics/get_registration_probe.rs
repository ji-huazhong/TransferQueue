// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

// Test-only output allocation / registration control. No network or API throughput.
mod contention {
    include!("get_registration_contention.rs");
}
mod retirement {
    include!("get_output_retirement.rs");
}
use super::*;
use crate::{output::BatchOutput, protocol::Field, transport::probe_gate::StartGate};
use serde_json::{Value, json};
use crate::copy_executor::CopyExecutor;
use rayon::prelude::*;
use std::{
    panic::{AssertUnwindSafe, catch_unwind},
    sync::mpsc,
    time::Instant,
};

fn page_bytes() -> usize {
    let size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    assert!(size > 0);
    size as usize
}

fn page_offsets(address: usize, length: usize, page: usize) -> impl Iterator<Item = usize> {
    std::iter::once(0)
        .filter(move |_| length > 0)
        .chain((page - address % page..length).step_by(page))
}

fn resident(address: *mut c_void, length: usize) -> Result<Value> {
    let page = page_bytes();
    let offset = address as usize % page;
    let size = length
        .checked_add(offset)
        .ok_or("residency length overflow")?;
    let mut pages = vec![0u8; size.div_ceil(page)];
    // Query only; include the allocation's edge pages without accessing bytes.
    let status = unsafe {
        libc::mincore(
            (address as usize - offset) as *mut c_void,
            size,
            pages.as_mut_ptr(),
        )
    };
    if status != 0 {
        return Err(std::io::Error::last_os_error().to_string());
    }
    Ok(json!({"pages":pages.len(), "resident_pages":pages.iter().filter(|b| **b & 1 != 0).count()}))
}

struct Counters {
    cpu: f64,
    minor: i64,
    major: i64,
}
impl Counters {
    fn read() -> Self {
        let mut clock: libc::timespec = unsafe { std::mem::zeroed() };
        let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
        assert_eq!(
            unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut clock) },
            0
        );
        assert_eq!(
            unsafe { libc::getrusage(libc::RUSAGE_THREAD, &mut usage) },
            0
        );
        Self {
            cpu: clock.tv_sec as f64 + clock.tv_nsec as f64 / 1e9,
            minor: usage.ru_minflt,
            major: usage.ru_majflt,
        }
    }
}

fn measure<T>(origin: Instant, action: impl FnOnce() -> Result<T>) -> Result<(T, Value)> {
    let before = Counters::read();
    let start = Instant::now();
    let result = action()?;
    let end = Instant::now();
    let after = Counters::read();
    Ok((
        result,
        json!({"start_ms":start.duration_since(origin).as_secs_f64()*1e3,
        "duration_ms":end.duration_since(start).as_secs_f64()*1e3,
        "thread_cpu_ms":(after.cpu-before.cpu)*1e3,
        "minor_faults":after.minor-before.minor, "major_faults":after.major-before.major}),
    ))
}

fn exclusive_column(output: &RegisteredOutput, length: usize) -> Result<()> {
    let mut end = 0;
    for range in &output.ranges {
        if range.start != end || range.end < range.start {
            return Err("probe requires full exclusive column".into());
        }
        end = range.end;
    }
    if end != length {
        return Err("probe column coverage mismatch".into());
    }
    Ok(())
}

fn touch_pages(output: &RegisteredOutput, length: usize) -> Result<usize> {
    exclusive_column(output, length)?;
    let pointer = output.address().cast::<u8>();
    let mut count = 0;
    for offset in page_offsets(pointer as usize, length, page_bytes()) {
        // SAFETY: the validated, unpublished grant exclusively owns this entire
        // column. Other owners have different columns; no DMA is submitted.
        unsafe {
            pointer.add(offset).write(0x5a);
        }
        count += 1;
    }
    Ok(count)
}

#[derive(Clone, Copy, PartialEq)]
enum Preparation {
    Direct,
    Touch,
    PopulateOwner,
    PopulatePool,
}
impl Preparation {
    fn name(self) -> &'static str {
        match self {
            Self::Direct => "direct",
            Self::Touch => "touch",
            Self::PopulateOwner => "populate_owner",
            Self::PopulatePool => "populate_pool",
        }
    }
}

// Full interior pages only: the edge pages can contain another allocation.
// This helper has no access to UCX handles. It requires the existing complete,
// exclusive, unpublished column grant, with no DMA started anywhere in it.
fn interior_pages(address: usize, length: usize, page: usize) -> Result<(usize, usize)> {
    if page == 0 { return Err("zero page size".into()); }
    let end = address.checked_add(length).ok_or("page range overflow")?;
    let skip = (page - address % page) % page;
    if skip > length { return Ok((address, 0)); }
    let start = address.checked_add(skip).ok_or("page range overflow")?;
    Ok((start, (end - start) / page * page))
}

fn populate_pages(output: &RegisteredOutput, length: usize) -> Result<Value> {
    exclusive_column(output, length)?;
    let (address, bytes) = interior_pages(output.address() as usize, length, page_bytes())?;
    let status = if bytes == 0 { 0 } else {
        // SAFETY: only complete, private anonymous pages within this live grant;
        // no source input, partial row grant or concurrent DMA may be passed.
        // The syscall may partially succeed on error. Never publish this output.
        unsafe { libc::madvise(address as *mut c_void, bytes, libc::MADV_POPULATE_WRITE) }
    };
    let errno = if status == 0 { None } else { std::io::Error::last_os_error().raw_os_error() };
    Ok(json!({"advised_bytes":bytes, "status":status, "errno":errno}))
}

fn preparation(
    input: &OwnerInput, mode: Preparation, copies: &CopyExecutor, origin: Instant,
) -> Result<Vec<Value>> {
    let prepare = |(allocation, granted): (&OutputAllocation, &RegisteredOutput)| -> Result<Value> {
        let (detail, mut timing) = measure(origin, || {
            if mode == Preparation::Touch {
                touch_pages(granted, allocation.len()).map(|pages| json!({"pages_written":pages}))
            } else { populate_pages(granted, allocation.len()) }
        })?;
        timing.as_object_mut().unwrap().extend(detail.as_object().unwrap().clone());
        Ok(timing)
    };
    match mode {
        Preparation::Direct => Ok(vec![]),
        Preparation::PopulatePool => copies.run(|| {
            input.allocations.par_iter().zip(input.write.outputs().par_iter())
                .map(prepare).collect::<Result<Vec<_>>>()
        })?,
        _ => input.allocations.iter().zip(input.write.outputs()).map(prepare).collect(),
    }
}

struct OwnerInput {
    allocations: Vec<OutputAllocation>,
    write: crate::output::RegisteredWrite,
}

fn inputs(
    rows: usize,
    columns: usize,
    row_bytes: usize,
    owners: usize,
) -> Result<(Arc<BatchOutput>, Vec<OwnerInput>)> {
    if rows == 0 || owners == 0 || owners > columns || row_bytes == 0 {
        return Err("invalid map probe dimensions".into());
    }
    let keys: Vec<_> = (0..rows).map(|row| format!("row-{row}")).collect();
    let fields: Vec<_> = (0..columns)
        .map(|column| Field {
            name: format!("field-{column}"),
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
        })
        .collect();
    let output = Arc::new(BatchOutput::new(
        keys.clone(),
        fields.clone(),
        vec![(0, rows)],
    )?);
    let groups: Vec<Vec<usize>> = (0..owners)
        .map(|owner| (owner..columns).step_by(owners).collect())
        .collect();
    let grants = output
        .begin(0, &keys)?
        .split_by(&[(0..rows).collect()], &groups)?;
    let inputs = grants
        .into_iter()
        .zip(groups)
        .map(|(grant, group)| {
            let allocations = grant.registration_allocations()?;
            let response = Response {
                keys: keys.clone(),
                fields: group.iter().map(|&column| fields[column].clone()).collect(),
                ..Default::default()
            };
            let header = rmp_serde::to_vec_named(&response).map_err(|e| e.to_string())?;
            let write = grant
                .prepare_registered(&header, &vec![rows * row_bytes; group.len()])
                .map_err(|e| match e {
                    ReadError::Invalid(e) | ReadError::Response(e) => e,
                })?;
            Ok(OwnerInput { allocations, write })
        })
        .collect::<Result<Vec<_>>>()?;
    Ok((output, inputs))
}

fn owner(
    input: OwnerInput,
    mode: Preparation,
    copies: &CopyExecutor,
    origin: Instant,
    gates: &[StartGate],
) -> Result<(Value, Arc<Channel>)> {
    let (channel, setup) = measure(origin, || Channel::open_mode(true).map(Arc::new))?;
    gates[0].wait(Duration::from_secs(60))?;
    let first_start = origin.elapsed().as_secs_f64() * 1e3;
    let mut before = vec![];
    for (allocation, granted) in input.allocations.iter().zip(input.write.outputs()) {
        exclusive_column(granted, allocation.len())?;
        before.push(resident(allocation.address(), allocation.len())?);
    }
    let (prepared, prepare_scope) = measure(origin, || preparation(&input, mode, copies, origin))?;
    let touches = if mode == Preparation::Touch { prepared.clone() } else { vec![] };
    let after_prepare: Vec<_> = input.allocations.iter()
        .map(|a| resident(a.address(), a.len())).collect::<Result<_>>()?;
    let addresses: Vec<_> = input
        .allocations
        .iter()
        .map(OutputAllocation::address)
        .collect();
    let lengths: Vec<_> = input
        .allocations
        .iter()
        .map(OutputAllocation::len)
        .collect();
    let mut targets = vec![];
    let mut first = vec![];
    for allocation in input.allocations {
        let (target, timing) = measure(origin, || Target::new(&channel, allocation))?;
        targets.push(target);
        first.push(timing);
    }
    let first_end = origin.elapsed().as_secs_f64() * 1e3;
    let after: Vec<_> = addresses
        .iter()
        .zip(&lengths)
        .map(|(&p, &n)| resident(p, n))
        .collect::<Result<_>>()?;
    gates[1].wait(Duration::from_secs(60))?;
    let (_, unmap_first) = measure(origin, || targets.iter_mut().try_for_each(Target::unmap))?;
    let allocations: Vec<_> = targets
        .into_iter()
        .map(|mut target| target.owner.take().unwrap())
        .collect();
    gates[2].wait(Duration::from_secs(60))?;
    let mut targets = vec![];
    let mut remap = vec![];
    for (allocation, &address) in allocations.into_iter().zip(&addresses) {
        assert_eq!(allocation.address(), address);
        let (target, timing) = measure(origin, || Target::new(&channel, allocation))?;
        targets.push(target);
        remap.push(timing);
    }
    gates[3].wait(Duration::from_secs(60))?;
    let (_, unmap_second) = measure(origin, || targets.iter_mut().try_for_each(Target::unmap))?;
    if mode == Preparation::Touch {
        for (granted, &length) in input.write.outputs().iter().zip(&lengths) {
            for offset in page_offsets(granted.address() as usize, length, page_bytes()) {
                // Only read the sentinel bytes explicitly initialized above.
                assert_eq!(
                    unsafe { granted.address().cast::<u8>().add(offset).read() },
                    0x5a
                );
            }
        }
    }
    drop(targets);
    drop(input.write); // Intentionally incomplete; never publish uninitialized data.
    let record = json!({"column_bytes":lengths,"context_setup":setup,"residency_before":before,
        "touch":touches,"first_map":first,"residency_after_first_map":after,
        "preparation":prepared,"prepare_scope":prepare_scope,"residency_after_prepare":after_prepare,
        "first_prepare_start_ms":first_start,"first_prepare_end_ms":first_end,
        "unmap_first":unmap_first,"same_allocation_remap":remap,"unmap_second":unmap_second,
        "same_addresses":true,"sentinels_valid":true});
    // The channel stays on this owner thread through the caller's allocation
    // release, matching the live registration-cache lifetime in ordinary GET.
    Ok((record, channel))
}

fn sample(
    rows: usize,
    columns: usize,
    row_bytes: usize,
    owners: usize,
    touch: bool,
) -> Result<Value> {
    sample_prepared(rows, columns, row_bytes, owners,
        if touch { Preparation::Touch } else { Preparation::Direct })
}

fn sample_prepared(
    rows: usize, columns: usize, row_bytes: usize, owners: usize, mode: Preparation,
) -> Result<Value> {
    let origin = Instant::now();
    // Diagnostic constant only; production budgets do not change. The actual
    // pool is lazy and its first startup is inside the measured preparation.
    let copies = CopyExecutor::new(32)?;
    let ((output, inputs), allocation) =
        measure(origin, || inputs(rows, columns, row_bytes, owners))?;
    let gates: Vec<_> = (0..4).map(|_| StartGate::new(owners)).collect();
    let release_gate = StartGate::new(owners + 1);
    let (records, release) = thread::scope(|scope| -> Result<(Vec<Value>, Value)> {
        let (send, receive) = mpsc::channel();
        for (index, input) in inputs.into_iter().enumerate() {
            let send = send.clone();
            let gates = &gates;
            let release_gate = &release_gate;
            let copies = &copies;
            scope.spawn(move || {
                let result = catch_unwind(AssertUnwindSafe(|| owner(input, mode, copies, origin, gates)))
                    .unwrap_or_else(|_| Err("registration probe owner panicked".into()));
                if result.is_err() {
                    for gate in gates {
                        gate.abort();
                    }
                    release_gate.abort();
                }
                match result {
                    Ok((record, channel)) => {
                        let sent = send.send((index, Ok(record))).is_ok();
                        drop(send); // Let the receiver finish before release_gate.
                        if sent {
                            let _ = release_gate.wait(Duration::from_secs(60));
                        } else {
                            release_gate.abort();
                        }
                        drop(channel); // No native context crosses threads.
                    }
                    Err(error) => {
                        let _ = send.send((index, Err(error)));
                    }
                }
            });
        }
        drop(send);
        let mut records = receive
            .into_iter()
            .map(|(index, result)| result.map(|r| (index, r)))
            .collect::<Result<Vec<_>>>()?;
        if records.len() != owners {
            release_gate.abort();
            return Err("registration probe missing owner".into());
        }
        records.sort_by_key(|(index, _)| *index);
        if output.finish().is_ok()
            || Arc::strong_count(&output) != 1
            || !output.has_exclusive_allocations()
        {
            release_gate.abort();
            return Err("registration probe output ownership invalid".into());
        }
        let (_, release) = measure(origin, || {
            drop(output);
            Ok(())
        })?;
        release_gate.wait(Duration::from_secs(60))?;
        Ok((
            records.into_iter().map(|(_, r)| r).collect::<Vec<_>>(),
            release,
        ))
    })?;
    Ok(
        json!({"rows":rows,"columns":columns,"row_bytes":row_bytes,"owners":owners,
        "pre_touch":mode == Preparation::Touch,"preparation_mode":mode.name(),
        "payload_bytes":rows*columns*row_bytes,"allocation_and_metadata":allocation,
        "owners_measurements":records,"release_while_contexts_live":release,
        "sample_wall_ms":origin.elapsed().as_secs_f64()*1e3,"unpublished":true}),
    )
}

#[test]
fn exclusive_page_touch_handles_edges_without_publishing_partial_output() {
    for row_bytes in [1, 7, page_bytes() + 17] {
        let (output, inputs) = inputs(3, 3, row_bytes, 2).unwrap();
        for input in inputs {
            for (allocation, grant) in input.allocations.iter().zip(input.write.outputs()) {
                let before = resident(allocation.address(), allocation.len()).unwrap();
                let touched = touch_pages(grant, allocation.len()).unwrap();
                let after = resident(allocation.address(), allocation.len()).unwrap();
                assert_eq!(before["pages"], after["pages"]);
                assert_eq!(after["resident_pages"], after["pages"]);
                assert_eq!(touched as u64, after["pages"].as_u64().unwrap());
                for offset in page_offsets(grant.address() as usize, allocation.len(), page_bytes())
                {
                    assert_eq!(
                        unsafe { grant.address().cast::<u8>().add(offset).read() },
                        0x5a
                    );
                }
            }
        }
        assert!(output.finish().is_err());
    }
}

#[test]
#[ignore = "requires real RC hardware; independent registration diagnostic, not API throughput"]
fn host_output_registration() {
    assert_eq!(
        std::env::var("UCX_REG_NONBLOCK_MEM_TYPES").as_deref(),
        Ok(""),
        "registration control requires explicitly disabled host nonblocking registration"
    );
    let reverse = std::env::var("TQ_GET_MAP_REVERSE").unwrap_or_else(|_| "0".into()) == "1";
    let mut points = vec![(1, 2, false), (1, 2, true), (8, 15, false), (8, 15, true)];
    if reverse {
        points.reverse();
    }
    let mut measurements = vec![];
    for (owners, columns, touch) in points {
        for round in 1..=2 {
            let mut record = sample(4096, columns, 131072, owners, touch).unwrap();
            record["round"] = round.into();
            measurements.push(record);
        }
    }
    println!(
        "TQGETMAP {}",
        json!({"schema":"tq.get-registration.v1","api_measurement":false,
        "network_measurement":false,"host_nonblocking_registration_configured":false,
        "page_bytes":page_bytes(),"reverse_cases":reverse,
        "measurements":measurements})
    );
}

#[test]
fn page_preparation_range_never_covers_unowned_edge_pages() {
    for page in [1, 4096, 65536] {
        for offset in [0, 1, page / 2, page - 1] {
            for length in [0, 1, page - 1, page, page * 3 + 17] {
                let address = page * 2 + offset;
                let (start, bytes) = interior_pages(address, length, page).unwrap();
                assert!(start >= address && start + bytes <= address + length);
                if bytes > 0 {
                    assert_eq!(start % page, 0);
                    assert_eq!(bytes % page, 0);
                    assert!(start - address < page);
                    assert!(address + length - start - bytes < page);
                }
            }
        }
    }
    assert!(interior_pages(usize::MAX, 1, 4096).is_err());
    assert!(interior_pages(0, 1, 0).is_err());
}

#[test]
fn page_preparation_preserves_values_and_rejects_partial_grants() {
    let length = page_bytes() * 3 + 17;
    let (output, mut inputs) = inputs(1, 1, length, 1).unwrap();
    let input = inputs.pop().unwrap();
    let granted = &input.write.outputs()[0];
    // This complete unpublished grant owns every byte, before any registration.
    unsafe { std::ptr::write_bytes(granted.address(), 0x5a, length) };
    let record = populate_pages(granted, length).unwrap();
    if record["status"] != 0 { assert!(record["errno"].is_number()); }
    // Populate changes page tables, not initialized application byte values.
    let bytes = unsafe { std::slice::from_raw_parts(granted.address().cast::<u8>(), length) };
    assert!(bytes.iter().all(|&b| b == 0x5a));
    drop(input);
    assert!(output.finish().is_err());
    let keys = vec!["a".into(), "b".into()];
    let field = Field { name:"f".into(), kind:"tensor".into(), dtype:"uint8".into(),
        shapes:crate::row_values::RowValues::Repeated { value:vec![length], count:2 },
        sizes:crate::row_values::RowValues::Repeated { value:length, count:2 } };
    let output = Arc::new(BatchOutput::new(keys.clone(), vec![field.clone()], vec![(0,2)]).unwrap());
    let mut children = output.begin(0, &keys).unwrap()
        .split_by(&[vec![0], vec![1]], &[vec![0]]).unwrap();
    let mut response_field = field;
    response_field.shapes = crate::row_values::RowValues::Repeated { value:vec![length], count:1 };
    response_field.sizes = crate::row_values::RowValues::Repeated { value:length, count:1 };
    let response = Response { keys:vec![keys[0].clone()], fields:vec![response_field], ..Default::default() };
    let write = children.remove(0).prepare_registered(
        &rmp_serde::to_vec_named(&response).unwrap(), &[length]).unwrap();
    assert!(populate_pages(&write.outputs()[0], length * 2).is_err());
    drop(write);
    drop(children);
    assert!(output.finish().is_err());
}

#[test]
fn page_preparation_pool_joins_all_columns_without_publishing_output() {
    let (output, inputs) = inputs(3, 5, page_bytes() + 17, 2).unwrap();
    let copies = CopyExecutor::new(2).unwrap();
    for input in inputs {
        let results = preparation(&input, Preparation::PopulatePool, &copies, Instant::now()).unwrap();
        assert_eq!(results.len(), input.allocations.len());
        for result in results { assert!(result["advised_bytes"].as_u64().unwrap() > 0); }
    }
    assert_eq!(Arc::strong_count(&output), 1);
    assert!(output.has_exclusive_allocations());
    assert!(output.finish().is_err());
}

#[test]
#[ignore = "requires real RC hardware; page preparation diagnostic, not API throughput"]
fn host_page_preparation() {
    assert_eq!(std::env::var("UCX_REG_NONBLOCK_MEM_TYPES").as_deref(), Ok(""));
    let reverse = std::env::var("TQ_GET_MAP_REVERSE").unwrap_or_else(|_| "0".into()) == "1";
    let mut points = vec![];
    for (owners, columns) in [(1, 2), (8, 15)] {
        for mode in [Preparation::Direct, Preparation::Touch,
                     Preparation::PopulateOwner, Preparation::PopulatePool] {
            points.push((owners, columns, mode));
        }
    }
    if reverse { points.reverse(); }
    let mut measurements = vec![];
    for (owners, columns, mode) in points {
        for round in 1..=2 {
            let mut record = sample_prepared(4096, columns, 131072, owners, mode).unwrap();
            record["round"] = round.into();
            measurements.push(record);
        }
    }
    println!("TQGETPAGE {}", json!({"schema":"tq.get-page-preparation.v1",
        "api_measurement":false,"network_measurement":false,
        "host_nonblocking_registration_configured":false,"copy_workers":32,
        "lazy_pool_initialization_in_prepare":true,"page_bytes":page_bytes(),
        "reverse_cases":reverse,"measurements":measurements}));
}
