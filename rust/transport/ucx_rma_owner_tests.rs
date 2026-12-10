// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

//! Exercise Rust ownership through the production native engine and real local
//! UCX reads. Native fault-injection tests cover delayed DMA and drain ordering.
use super::*;
use crate::{output::BatchOutput, protocol::Field};

const BUDGET: Budget = Budget {
    bytes: 128,
    operations: 2,
};

// Match the production owner handle; it remains confined to this test thread.
#[allow(clippy::arc_with_non_send_sync)]
fn channel() -> Arc<Channel> {
    connect_self(Channel::open_mode(true).unwrap())
}

#[allow(clippy::arc_with_non_send_sync)]
fn connect_self(channel: Channel) -> Arc<Channel> {
    let channel = Arc::new(channel);
    let mut address = std::ptr::null_mut();
    let mut length = 0;
    check(unsafe {
        tq_ucx_address(
            channel.as_ptr(),
            &mut address,
            &mut length,
            std::ptr::null_mut(),
        )
    })
    .unwrap();
    let status = unsafe { tq_ucx_connect(channel.as_ptr(), address, std::ptr::null_mut()) };
    unsafe { tq_ucx_release_address(channel.as_ptr(), address) };
    check(status).unwrap();
    channel
}

#[test]
fn shared_worker_survives_concurrent_reads_factory_drop_and_owner_failure() {
    use std::sync::mpsc;
    let factory = Arc::new(SharedContext::default());
    let (ready, received) = mpsc::channel();
    let (failed, after_failure) = mpsc::channel();
    let mut after_failure = Some(after_failure);
    let mut releases = vec![];
    let mut workers = vec![];
    for index in 0..2 {
        let factory = Arc::clone(&factory);
        let ready = ready.clone();
        let failed = failed.clone();
        let after_failure = (index == 1).then(|| after_failure.take().unwrap());
        let (release, start) = mpsc::channel();
        releases.push(release);
        workers.push(std::thread::spawn(move || {
            let channel = connect_self(factory.open_channel().unwrap());
            drop(factory);
            ready
                .send((channel.context_identity(), channel.worker_identity()))
                .unwrap();
            start.recv_timeout(Duration::from_secs(10)).unwrap();
            let read = || {
                let fixture = fixture(&channel);
                let mut engine =
                    ReadEngine::new(Arc::clone(&channel), BUDGET, 1, fixture.job.reads.len())
                        .unwrap();
                let ticket = unsafe { engine.submit(fixture.job, Duration::from_secs(5)) }.unwrap();
                while !engine.poll().unwrap() {}
                finish(
                    engine.take(&ticket).unwrap(),
                    &fixture.output,
                    &fixture.expected,
                );
            };
            for _ in 0..8 {
                read();
            }
            if let Some(after_failure) = after_failure {
                after_failure.recv_timeout(Duration::from_secs(10)).unwrap();
                read();
            } else {
                unsafe { tq_ucx_fail(channel.as_ptr()) };
                drop(channel);
                failed.send(()).unwrap();
            }
        }));
    }
    let first = received.recv_timeout(Duration::from_secs(10)).unwrap();
    let second = received.recv_timeout(Duration::from_secs(10)).unwrap();
    assert_eq!(first == second, factory.is_shared());
    drop(factory);
    for release in releases {
        release.send(()).unwrap();
    }
    for worker in workers {
        worker.join().unwrap();
    }
}

struct Fixture {
    output: Arc<BatchOutput>,
    expected: Vec<u8>,
    descriptor: Descriptor,
    // Represents the server's export, retained until client completion/drain.
    _source: registered::RegisteredRegion<'static>,
    job: PreparedReads,
}

fn fixture(channel: &Arc<Channel>) -> Fixture {
    let sizes = vec![257, 13, 511, 0];
    let keys: Vec<_> = (0..sizes.len()).map(|r| format!("row-{r}")).collect();
    let field = Field {
        name: "value".into(),
        kind: "tensor".into(),
        dtype: "uint8".into(),
        shapes: sizes.iter().map(|&n| vec![n]).collect(),
        sizes: sizes.clone().into(),
    };
    let output = Arc::new(
        BatchOutput::new(keys.clone(), vec![field.clone()], vec![(0, keys.len())]).unwrap(),
    );
    let grant = output.begin(0, &keys).unwrap();
    let expected: Vec<_> = (0..sizes.iter().sum())
        .map(|i: usize| (i % 251) as u8)
        .collect();
    let source = registered::RegisteredRegion::owned(
        Arc::clone(channel),
        Arc::new(expected.clone()),
        0..expected.len(),
    )
    .unwrap();
    let buffer = source.send_buffer(0..expected.len()).unwrap();
    let mut key = std::ptr::null_mut();
    let mut length = 0;
    check(unsafe { tq_ucx_region_pack(channel.as_ptr(), buffer.region, &mut key, &mut length) })
        .unwrap();
    let packed = unsafe { std::slice::from_raw_parts(key.cast::<u8>(), length) }.to_vec();
    unsafe { tq_ucx_key_release(key) };
    let mut descriptor = Descriptor {
        version: 1,
        response: Response {
            keys,
            fields: vec![field],
            ..Default::default()
        },
        regions: vec![RegionDescriptor {
            address: buffer.data as usize as u64,
            length: expected.len(),
            key: rmpv::Value::Binary(packed),
        }],
        payload: vec![vec![SourceSpan {
            region: 0,
            offset: 0,
            length: expected.len(),
        }]],
    };
    let write = grant
        .prepare_write(&mut descriptor.response, &[expected.len()])
        .unwrap();
    let keys = vec![RemoteKey::new(channel, &descriptor.regions[0]).unwrap()];
    let lease = Rc::new(ReadLease {
        targets: Rc::new(Targets {
            windows: vec![
                Target::new(
                    channel,
                    OutputAllocation::scratch(expected.len(), None).unwrap(),
                )
                .unwrap(),
            ],
        }),
        keys,
        write,
    });
    let copied = rmp_serde::from_slice(&rmp_serde::to_vec_named(&descriptor).unwrap()).unwrap();
    let mut reads: Vec<_> = ReadPlan::new(copied, Rc::clone(&lease), 64)
        .unwrap()
        .collect();
    redirect_to_window(&mut reads, &lease);
    let count = reads.len();
    Fixture {
        output,
        expected,
        descriptor,
        _source: source,
        job: PreparedReads {
            reads,
            lease,
            attribution: (0..count).map(|i| (trace::context(), i)).collect(),
            bytes: buffer.length,
        },
    }
}

// This single-column fixture retains a separate receive window so native
// engine tests exercise the same ownership boundary as the production path.
fn redirect_to_window(reads: &mut [Read], lease: &ReadLease) {
    let window = &lease.targets.windows[0];
    let owner = window.owner.as_ref().unwrap();
    let output = &lease.write.outputs()[0];
    for read in reads {
        let offset = (read.target as usize)
            .checked_sub(output.address() as usize)
            .unwrap();
        assert!(offset + read.length <= owner.len());
        read.target = unsafe { owner.address().cast::<u8>().add(offset) }.cast();
        read.local = window.handle.get().unwrap().as_ptr();
    }
}

fn finish(completed: Completed, output: &BatchOutput, expected: &[u8]) {
    assert!(
        output.finish().is_err(),
        "Read completion must not publish output"
    );
    completed.emit();
    publish(completed.job, output, expected);
}

fn publish(job: PreparedReads, output: &BatchOutput, expected: &[u8]) {
    let ReadLease {
        keys,
        targets,
        write,
    } = Rc::try_unwrap(job.lease).unwrap_or_else(|_| panic!("Read lease still retained"));
    drop(keys);
    let mut targets = Rc::try_unwrap(targets).unwrap_or_else(|_| panic!("targets still retained"));
    let source = targets.windows[0]
        .owner
        .as_ref()
        .unwrap()
        .address()
        .cast::<u8>();
    let destination = &write.outputs()[0];
    for range in &destination.ranges {
        // SAFETY: DMA has drained; the live grant owns these destination ranges.
        unsafe {
            std::ptr::copy_nonoverlapping(
                source.add(range.start),
                destination.address().cast::<u8>().add(range.start),
                range.len(),
            );
        }
    }
    for target in &mut targets.windows {
        target.unmap().unwrap();
    }
    drop(targets);
    // SAFETY: all windows completed and were checked; no key/registration or
    // extra lease remains. This self-peer fixture has no source ACK protocol.
    unsafe { write.complete() };
    assert_eq!(output.finish().unwrap(), vec![expected.to_vec()]);
}

#[test]
fn bounded_windows_read_disjoint_and_repeated_source_spans() {
    unsafe extern "C" {
        fn tq_ucx_readv(
            channel: *mut c_void,
            reads: *const Read,
            count: usize,
            operations: usize,
            bytes: usize,
            timeout: f64,
            traces: *mut FrameTrace,
            progress: *mut ProgressTrace,
            stats: *mut Stats,
        ) -> c_int;
    }
    for (capacity, bytes) in [(1, 1), (2, 37), (7, 129), (128, usize::MAX)] {
        let channel = channel();
        let mut fixture = fixture(&channel);
        let spans = [0..200, 500..700, 100..481];
        let expected: Vec<_> = spans
            .iter()
            .flat_map(|r| fixture.expected[r.clone()].iter().copied())
            .collect();
        fixture.descriptor.payload[0] = spans
            .into_iter()
            .map(|r| SourceSpan {
                region: 0,
                offset: r.start,
                length: r.len(),
            })
            .collect();
        let mut cursor =
            ReadPlan::new(fixture.descriptor, Rc::clone(&fixture.job.lease), 64).unwrap();
        let mut completed = 0;
        loop {
            let mut window = cursor.window(capacity, bytes).unwrap();
            if window.is_empty() {
                break;
            }
            assert!(window.len() <= capacity && window.iter().all(|r| r.length <= 64));
            assert!(window.iter().map(|r| r.length).sum::<usize>() <= bytes);
            redirect_to_window(&mut window, &fixture.job.lease);
            let mut stats = Stats::default();
            // Each window uses the production synchronous adapter over the same
            // native engine. All allocations, grants and keys stay borrowed by
            // the cursor until every window has completed/drained.
            check(unsafe {
                tq_ucx_readv(
                    channel.as_ptr(),
                    window.as_ptr(),
                    window.len(),
                    BUDGET.operations,
                    BUDGET.bytes,
                    5.0,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    &mut stats,
                )
            })
            .unwrap();
            assert_eq!(stats.completed, window.len());
            completed += stats.bytes;
            assert!(fixture.output.finish().is_err());
        }
        assert_eq!(completed, expected.len());
        assert!(cursor.window(capacity, bytes).unwrap().is_empty());
        drop(cursor);
        publish(fixture.job, &fixture.output, &expected);
    }
}

#[test]
fn invalid_last_span_is_rejected_before_any_window() {
    for invalid in 0..3 {
        let channel = channel();
        let mut fixture = fixture(&channel);
        let size = fixture.expected.len();
        fixture.descriptor.payload[0] = vec![
            SourceSpan {
                region: 0,
                offset: 0,
                length: size - 1,
            },
            SourceSpan {
                region: usize::from(invalid == 0),
                offset: if invalid == 1 { size } else { size - 1 },
                length: usize::from(invalid != 2),
            },
        ];
        assert!(ReadPlan::new(fixture.descriptor, Rc::clone(&fixture.job.lease), 64).is_err());
        assert!(fixture.output.finish().is_err());
    }
}

#[test]
fn moves_and_interleaved_batches_keep_borrows_and_outputs_private() {
    let channel = channel();
    let a = fixture(&channel);
    let b = fixture(&channel);
    let mut engine =
        ReadEngine::new(channel, BUDGET, 2, a.job.reads.len() + b.job.reads.len()).unwrap();
    // SAFETY: fixture builds owned plans through production response validation.
    let first = unsafe { engine.submit(a.job, Duration::from_secs(5)) }.unwrap();
    assert!(engine.take(&first).err().unwrap().contains("in progress"));
    // Moving the engine and inserting another BTreeMap entry must not move any
    // memory borrowed by C, including the progress and per-frame observations.
    let mut engine = Box::new(engine);
    let second = unsafe { engine.submit(b.job, Duration::from_secs(5)) }.unwrap();
    assert!(!engine.poll().unwrap());
    assert_eq!(engine.stats().unwrap().submitted, 1);
    assert!(a.output.finish().is_err() && b.output.finish().is_err());
    while !engine.poll().unwrap() {}
    let stats = engine.stats().unwrap();
    assert_eq!(stats.submitted, stats.completed);
    assert_eq!(stats.bytes, a.expected.len() + b.expected.len());
    assert!(stats.peak_operations <= BUDGET.operations && stats.peak_bytes <= BUDGET.bytes);
    let b_done = engine.take(&second).unwrap();
    assert!(engine.take(&second).err().unwrap().contains("consumed"));
    let a_done = engine.take(&first).unwrap();
    drop(engine);
    finish(a_done, &a.output, &a.expected);
    finish(b_done, &b.output, &b.expected);
}

#[test]
fn failed_admission_releases_only_rejected_job() {
    let channel = channel();
    let a = fixture(&channel);
    let b = fixture(&channel);
    let mut engine =
        ReadEngine::new(channel, BUDGET, 1, a.job.reads.len() + b.job.reads.len()).unwrap();
    let first = unsafe { engine.submit(a.job, Duration::from_secs(5)) }.unwrap();
    assert!(unsafe { engine.submit(b.job, Duration::from_secs(5)) }.is_err());
    assert!(b.output.has_exclusive_allocations());
    assert!(b.output.finish().is_err());
    while !engine.poll().unwrap() {}
    let done = engine.take(&first).unwrap();
    drop(engine);
    finish(done, &a.output, &a.expected);
}

#[test]
fn dropping_unfinished_engine_fails_output_and_releases_all_owners() {
    for post in [false, true] {
        let channel = channel();
        let a = fixture(&channel);
        let mut engine = ReadEngine::new(channel, BUDGET, 1, a.job.reads.len()).unwrap();
        unsafe { engine.submit(a.job, Duration::from_secs(5)) }.unwrap();
        if post {
            assert!(!engine.poll().unwrap());
        }
        assert!(!a.output.has_exclusive_allocations());
        drop(engine);
        assert!(a.output.has_exclusive_allocations());
        assert!(a.output.finish().is_err());
    }
}

#[test]
fn pending_control_receive_does_not_block_read_progress() {
    let channel = channel();
    let fixture = fixture(&channel);
    let mut response = control_receive::ResponseReceive::new(
        Arc::clone(&channel),
        control_receive::MetadataBudget::new(),
        Duration::from_secs(5),
    )
    .unwrap();
    let mut engine =
        ReadEngine::new(Arc::clone(&channel), BUDGET, 1, fixture.job.reads.len()).unwrap();
    let ticket = unsafe { engine.submit(fixture.job, Duration::from_secs(5)) }.unwrap();
    loop {
        assert!(response.poll().unwrap().is_none());
        if engine.poll().unwrap() {
            break;
        }
    }
    let done = engine.take(&ticket).unwrap();
    // Complete Read is still private. Canceling the unrelated expected response
    // closes this owner but cannot publish or invalidate the completed bytes.
    assert!(fixture.output.finish().is_err());
    drop(response);
    drop(engine);
    finish(done, &fixture.output, &fixture.expected);
}

#[test]
fn late_bad_control_drains_reads_without_publishing_output() {
    let channel = channel();
    let fixture = fixture(&channel);
    let mut response = control_receive::ResponseReceive::new(
        Arc::clone(&channel),
        control_receive::MetadataBudget::new(),
        Duration::from_secs(5),
    )
    .unwrap();
    let mut engine =
        ReadEngine::new(Arc::clone(&channel), BUDGET, 1, fixture.job.reads.len()).unwrap();
    unsafe { engine.submit(fixture.job, Duration::from_secs(5)) }.unwrap();
    assert!(!engine.poll().unwrap());
    let malformed = [0u8; 16];
    check(unsafe {
        tq_ucx_send(
            channel.as_ptr(),
            malformed.as_ptr().cast(),
            malformed.len(),
            5.0,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    })
    .unwrap();
    loop {
        if response.poll().is_err() {
            break;
        }
    }
    assert!(engine.poll().is_err());
    assert!(!fixture.output.has_exclusive_allocations());
    drop(response);
    drop(engine);
    assert!(fixture.output.has_exclusive_allocations());
    assert!(fixture.output.finish().is_err());
}

#[test]
fn timeout_drains_before_releasing_failed_output() {
    let channel = channel();
    let a = fixture(&channel);
    let mut engine = ReadEngine::new(channel, BUDGET, 1, a.job.reads.len()).unwrap();
    unsafe { engine.submit(a.job, Duration::from_nanos(1)) }.unwrap();
    std::thread::sleep(Duration::from_millis(1));
    assert!(engine.poll().is_err());
    drop(engine);
    assert!(a.output.has_exclusive_allocations());
    assert!(a.output.finish().is_err());
}

#[test]
fn tickets_cannot_alias_across_live_or_recreated_engines() {
    let first_channel = channel();
    let a = fixture(&first_channel);
    let mut first_engine =
        ReadEngine::new(Arc::clone(&first_channel), BUDGET, 1, a.job.reads.len()).unwrap();
    let first = unsafe { first_engine.submit(a.job, Duration::from_secs(5)) }.unwrap();
    let second_channel = channel();
    let b = fixture(&second_channel);
    let mut second_engine = ReadEngine::new(second_channel, BUDGET, 1, b.job.reads.len()).unwrap();
    let second = unsafe { second_engine.submit(b.job, Duration::from_secs(5)) }.unwrap();
    assert!(
        second_engine
            .take(&first)
            .err()
            .unwrap()
            .contains("another engine")
    );
    while !first_engine.poll().unwrap() {}
    let done = first_engine.take(&first).unwrap();
    drop(first_engine);
    finish(done, &a.output, &a.expected);
    let mut recreated = ReadEngine::new(first_channel, BUDGET, 1, 1).unwrap();
    assert!(
        recreated
            .take(&first)
            .err()
            .unwrap()
            .contains("another engine")
    );
    while !second_engine.poll().unwrap() {}
    let done = second_engine.take(&second).unwrap();
    drop(second_engine);
    finish(done, &b.output, &b.expected);
}

#[test]
fn incorrect_completion_ledger_never_publishes_output() {
    let channel = channel();
    let mut a = fixture(&channel);
    // Corrupt only the expected count to exercise Rust's independent byte
    // ledger. Pointer ownership and exclusive coverage remain valid.
    a.job.bytes += 1;
    let mut engine = ReadEngine::new(channel, BUDGET, 1, a.job.reads.len()).unwrap();
    let ticket = unsafe { engine.submit(a.job, Duration::from_secs(5)) }.unwrap();
    while !engine.poll().unwrap() {}
    assert!(engine.take(&ticket).err().unwrap().contains("ledger"));
    drop(engine);
    assert!(a.output.has_exclusive_allocations());
    assert!(a.output.finish().is_err());
}
