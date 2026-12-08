// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

//! Exercise the production group loop with a peer gated on actual Read
//! completion. No sleep-based ordering and no replacement transport engine.
use super::*;
use crate::{output::BatchOutput, protocol::Field, transport::OutputRequest};
use std::{cell::RefCell, sync::mpsc, thread};

#[test]
fn concurrent_registration_key_packing_and_close_preserve_shared_context() {
    let factory = Arc::new(context::SharedContext::default());
    let start = Arc::new(crate::transport::probe_gate::StartGate::new(8));
    let owners: Vec<_> = (0..8)
        .map(|id| {
            let factory = Arc::clone(&factory);
            let start = Arc::clone(&start);
            thread::spawn(move || {
                let channel = Arc::new(factory.open_channel().unwrap());
                start.wait(Duration::from_secs(30)).unwrap();
                for round in 0..64 {
                    let length = (1 + (round + id) % 16) * 16384;
                    let bytes = Arc::new(vec![id as u8; length]);
                    let mut region =
                        registered::RegisteredRegion::owned(Arc::clone(&channel), bytes, 0..length)
                            .unwrap();
                    let key =
                        pack_region(&channel, region.send_buffer(0..length).unwrap()).unwrap();
                    assert_eq!(key.length, length);
                    region.unmap().unwrap();
                }
            })
        })
        .collect();
    for owner in owners {
        owner.join().unwrap();
    }
    factory.close();
}

type CompletionGate = (mpsc::Sender<()>, Arc<BatchOutput>);
thread_local! {
    static FIRST_WINDOW: RefCell<Option<CompletionGate>> = const { RefCell::new(None) };
    static COMPLETION: RefCell<Option<(usize, usize, usize)>> = const { RefCell::new(None) };
    static MAPPINGS: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
    static UNMAPPINGS: Cell<usize> = const { Cell::new(0) };
    static FAIL_MAP: Cell<Option<usize>> = const { Cell::new(None) };
    static COPY_GATE: RefCell<Option<CopyGate>> = const { RefCell::new(None) };
    static READ_ERROR: RefCell<Option<mpsc::Sender<()>>> = const { RefCell::new(None) };
    static COPYING: RefCell<Option<Arc<AtomicBool>>> = const { RefCell::new(None) };
    static LAZY_MAP: RefCell<Option<(bool, Vec<usize>)>> = const { RefCell::new(None) };
    static KEY_UNPACKS: Cell<usize> = const { Cell::new(0) };
    static PEER_ACKS: RefCell<Option<(usize, usize, mpsc::Sender<()>)>> = const { RefCell::new(None) };
}

pub(super) fn acknowledged_peer(endpoint: usize) {
    PEER_ACKS.with(|slot| {
        let mut gate = slot.borrow_mut();
        if let Some((peer, remaining, _)) = gate.as_mut()
            && *peer == endpoint
        {
            *remaining -= 1;
            if *remaining == 0 {
                gate.take().unwrap().2.send(()).unwrap();
            }
        }
    });
}

pub(super) fn unpacked_key() {
    KEY_UNPACKS.set(KEY_UNPACKS.get() + 1);
}

pub(super) fn before_lazy_map(submitted: usize) -> Result<()> {
    LAZY_MAP.with(|slot| {
        if let Some((fail, observed)) = slot.borrow_mut().as_mut() {
            observed.push(submitted);
            if *fail {
                return Err("injected target registration failure".into());
            }
        }
        Ok(())
    })
}

pub(super) struct CopyGate {
    started: mpsc::Sender<()>,
    release: mpsc::Receiver<()>,
    active: Arc<AtomicBool>,
    fail: bool,
}

impl CopyGate {
    pub(super) fn wait(&self) -> Result<()> {
        self.started.send(()).unwrap();
        self.release.recv_timeout(TIMEOUT).unwrap();
        if self.fail {
            Err("injected output copy failure".into())
        } else {
            Ok(())
        }
    }
}

impl Drop for CopyGate {
    fn drop(&mut self) {
        self.active.store(false, Ordering::Release);
    }
}

pub(super) fn enqueue_copy<'scope>(
    scope: &rayon::Scope<'scope>,
    slot: usize,
    notify: mpsc::Sender<(usize, Result<()>)>,
    enqueue: impl FnOnce(&rayon::Scope<'scope>, mpsc::Sender<(usize, Result<()>)>) + Send + 'scope,
) {
    let gate = COPY_GATE.with(|slot| slot.borrow_mut().take());
    if let Some(gate) = gate {
        scope.spawn(move |scope| {
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                gate.wait()?;
                let (done, ready) = mpsc::channel();
                enqueue(scope, done);
                // This test dispatches from a different thread than the owner.
                // Forward only after enqueue returns and ends its source borrows.
                ready
                    .recv_timeout(TIMEOUT)
                    .map_err(|error| error.to_string())?
                    .1
            }))
            .unwrap_or_else(|_| Err("RMA output copy panicked".into()));
            drop(gate);
            let _ = notify.send((slot, result));
        });
    } else {
        enqueue(scope, notify);
    }
}

pub(super) fn read_failed() {
    READ_ERROR.with(|slot| {
        if let Some(sender) = slot.borrow_mut().take() {
            sender.send(()).unwrap();
        }
    });
}

pub(super) fn before_unmap() {
    UNMAPPINGS.set(UNMAPPINGS.get() + 1);
    COPYING.with(|slot| {
        if let Some(active) = &*slot.borrow() {
            assert!(
                !active.load(Ordering::Acquire),
                "registration released before CPU copy joined"
            );
        }
    });
}

pub(super) fn mapped_target(bytes: usize) -> Result<()> {
    if FAIL_MAP.get() == Some(MAPPINGS.with(|m| m.borrow().len())) {
        return Err("injected target registration failure".into());
    }
    MAPPINGS.with(|m| m.borrow_mut().push(bytes));
    Ok(())
}

pub(super) fn record_completion(limit: usize, peak: usize, bytes: usize) {
    COMPLETION.with(|slot| *slot.borrow_mut() = Some((limit, peak, bytes)));
}

pub(super) fn completed_window() {
    FIRST_WINDOW.with(|slot| {
        if let Some((notify, output)) = slot.borrow_mut().take() {
            assert!(output.finish().is_err(), "a Read window published output");
            notify.send(()).unwrap();
        }
    });
}

struct ResetGate;
impl Drop for ResetGate {
    fn drop(&mut self) {
        FIRST_WINDOW.with(|slot| slot.borrow_mut().take());
        COMPLETION.with(|slot| slot.borrow_mut().take());
        MAPPINGS.with(|slot| slot.borrow_mut().clear());
        UNMAPPINGS.set(0);
        FAIL_MAP.set(None);
        COPY_GATE.with(|slot| slot.borrow_mut().take());
        READ_ERROR.with(|slot| slot.borrow_mut().take());
        COPYING.with(|slot| slot.borrow_mut().take());
        LAZY_MAP.with(|slot| slot.borrow_mut().take());
        KEY_UNPACKS.set(0);
        PEER_ACKS.with(|slot| slot.borrow_mut().take());
    }
}

const BYTES: usize = 65537;
const TIMEOUT: Duration = Duration::from_secs(10);

#[test]
fn prepared_receive_windows_follow_owner_credit_and_release_partial_registration() {
    for credit in [1, 73, 2 * BYTES] {
        for fail in [false, true] {
            let _reset = ResetGate;
            let mut group =
                PeerGroup::connect(&["ucx://127.0.0.1:1".into()], TIMEOUT, credit).unwrap();
            assert!(MAPPINGS.with(|slot| slot.borrow().is_empty()));
            if fail {
                FAIL_MAP.set(Some(usize::from(credit > 1)));
                assert!(group.prepare_receive().is_err());
            } else {
                group.prepare_receive().unwrap();
                group.prepare_receive().unwrap();
                assert_eq!(
                    MAPPINGS.with(|slot| slot.borrow().iter().sum::<usize>()),
                    credit
                );
            }
            assert_eq!(UNMAPPINGS.get(), 0);
            drop(group);
            assert_eq!(UNMAPPINGS.get(), MAPPINGS.with(|slot| slot.borrow().len()));
        }
    }
}

#[test]
fn receive_registration_survives_changing_shapes_credits_and_peers() {
    const CREDIT: usize = 2 * BYTES + 1;
    for ready in [false, true] {
        let _reset = ResetGate;
        let service = Arc::new(Service::default());
        let sizes = [0, 7, BYTES + 1, 2 * BYTES];
        let stored: Vec<_> = (0..sizes.len()).map(|i| format!("row-{i}")).collect();
        let field = |rows: &[usize]| Field {
            shapes: rows.iter().map(|&i| vec![sizes[i]]).collect(),
            sizes: rows.iter().map(|&i| sizes[i]).collect(),
            ..field(rows.len())
        };
        let request = |op: &str, keys: Vec<String>| Request {
            version: protocol::VERSION,
            op: op.into(),
            partition: "test".into(),
            keys,
            finalize: true,
            ..Default::default()
        };
        let frame = |request: &Request| Frame::Owned(rmp_serde::to_vec_named(request).unwrap());
        let mut put = request("put", stored.clone());
        put.fields = vec![field(&[0, 1, 2, 3])];
        let expected = |rows: &[usize]| -> Vec<u8> {
            rows.iter()
                .flat_map(|&i| vec![7 + i as u8; sizes[i]])
                .collect()
        };
        service
            .prepare_frames(vec![frame(&put), Frame::Owned(expected(&[0, 1, 2, 3]))])
            .unwrap();
        let mut endpoints = vec![];
        let mut workers = vec![];
        for _ in 0..2 {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            endpoints.push(format!("ucx://{}", listener.local_addr().unwrap()));
            let service = Arc::clone(&service);
            workers.push(thread::spawn(move || {
                let (socket, _) = listener.accept().unwrap();
                let mut connection =
                    Connection::handshake_mode(socket, TIMEOUT, true, true).unwrap();
                let cache = BufferPool::new("test.pool", CREDIT);
                for _ in 0..4 {
                    let packet = connection.receive_shared(TIMEOUT).unwrap().unwrap();
                    connection.reply(&service, packet, &cache).unwrap();
                }
            }));
        }
        let mut group = PeerGroup::connect(&endpoints, TIMEOUT, CREDIT).unwrap();
        if ready {
            group.prepare_receive().unwrap();
        }
        let copies = CopyExecutor::new(2).unwrap();
        let mut retained = vec![];
        for (index, (rows, credit)) in [
            (vec![0, 1, 2, 3], CREDIT),
            (vec![1], 1),
            (vec![2, 0, 2], CREDIT - 1),
            (vec![0], 1),
            (vec![3, 1], CREDIT),
            (vec![1, 0], 3),
            (vec![3, 2, 0, 1], CREDIT),
            (vec![2], CREDIT / 2),
        ]
        .into_iter()
        .enumerate()
        {
            let keys: Vec<_> = rows.iter().map(|&i| stored[i].clone()).collect();
            let output = Arc::new(
                BatchOutput::new(keys.clone(), vec![field(&rows)], vec![(0, rows.len())]).unwrap(),
            );
            group
                .call_into(
                    vec![OutputRequest {
                        endpoint: index % 2,
                        packet: vec![frame(&request("get_rma", keys.clone()))],
                        grant: output.begin(0, &keys).unwrap(),
                        context: trace::context(),
                        read_bytes: std::num::NonZeroUsize::new(credit),
                    }],
                    None,
                    &copies,
                )
                .unwrap();
            assert_eq!(
                MAPPINGS.with(|slot| slot.borrow().iter().sum::<usize>()),
                CREDIT
            );
            assert_eq!(UNMAPPINGS.get(), 0);
            let result = output.finish().unwrap();
            assert_eq!(result[0], expected(&rows));
            retained.push((result, rows));
        }
        drop(group);
        assert_eq!(UNMAPPINGS.get(), 2);
        for worker in workers {
            worker.join().unwrap();
        }
        for (result, rows) in retained {
            assert_eq!(result[0], expected(&rows));
        }
    }
}

#[test]
fn readiness_reuses_bounded_server_window_across_put_and_get() {
    for capacity in [0, BYTES, 2 * BYTES] {
        let _reset = ResetGate;
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let worker = thread::spawn(move || {
            let (socket, _) = listener.accept().unwrap();
            let mut connection = Connection::finish_handshake(
                Channel::open_mode(true).unwrap(),
                socket,
                TIMEOUT,
                true,
                BYTES,
            )
            .unwrap();
            let service = Service::default();
            let cache = Arc::new(BufferPool::new("test.pool", capacity));
            connection.payload_cache = Some(Arc::clone(&cache));
            let mut address = None;
            for index in 0..7 {
                let packet = connection.receive_shared(TIMEOUT).unwrap().unwrap();
                connection.reply(&service, packet, &cache).unwrap();
                if index == 0 || (index < 3 && capacity == 0) {
                    assert!(connection.payload_window.is_none());
                } else if capacity == 2 * BYTES {
                    let window = connection.payload_window.as_ref().unwrap();
                    assert_eq!(*address.get_or_insert(window.address()), window.address());
                    assert_eq!(
                        window.slots,
                        if index >= 4 && index % 2 == 0 { 1 } else { 2 }
                    );
                    assert!(cache.reserve(1).is_none());
                } else if index < 3 {
                    assert_eq!(connection.payload_window.as_ref().unwrap().slots, 1);
                    assert!(cache.reserve(1).is_none());
                }
            }
            drop(connection);
            assert_eq!(cache.reserve(capacity).is_some(), capacity > 0);
        });
        let socket = TcpStream::connect(address).unwrap();
        let mut connection = Connection::finish_handshake(
            Channel::open_mode(true).unwrap(),
            socket,
            TIMEOUT,
            false,
            BYTES,
        )
        .unwrap();
        connection.rma_budget = Some(Budget::new(2 * BYTES).unwrap());
        let request = |op: &str, keys: Vec<String>| Request {
            version: protocol::VERSION,
            op: op.into(),
            partition: "test".into(),
            keys,
            finalize: true,
            ..Default::default()
        };
        let frame = |request: &Request| Frame::Owned(rmp_serde::to_vec_named(request).unwrap());
        for prepare_transport in [false, true, true] {
            let mut ping = request("ping", vec![]);
            ping.prepare_transport = prepare_transport;
            let reply = connection.call(vec![frame(&ping)], None).unwrap();
            let response: Response = rmp_serde::from_slice(&reply[0]).unwrap();
            assert!(response.error.is_none());
            assert_eq!(response.data.as_u64(), Some(protocol::VERSION as u64));
        }
        let keys = vec!["first".into(), "second".into()];
        let copies = CopyExecutor::new(2).unwrap();
        let mut retained = vec![];
        for value in [7, 11] {
            let mut put = request("put", keys.clone());
            put.fields = vec![field(2)];
            let reply = connection
                .call(vec![frame(&put), vec![value; 2 * BYTES].into()], None)
                .unwrap();
            let response: Response = rmp_serde::from_slice(&reply[0]).unwrap();
            assert!(response.error.is_none());
            let output =
                Arc::new(BatchOutput::new(keys.clone(), vec![field(2)], vec![(0, 2)]).unwrap());
            connection
                .call_rma(
                    vec![frame(&request("get_rma", keys.clone()))],
                    None,
                    output.begin(0, &keys).unwrap(),
                    &copies,
                )
                .unwrap();
            retained.push((output.finish().unwrap(), value));
        }
        worker.join().unwrap();
        for (output, value) in retained {
            assert_eq!(output, vec![vec![value; 2 * BYTES]]);
        }
    }
}

#[test]
fn cached_source_windows_preserve_snapshot_rows_across_clear_and_reuse() {
    for capacity in [0, BYTES, 2 * BYTES] {
        let _reset = ResetGate;
        let service = Service::default();
        let stored: Vec<String> = (0..3).map(|i| format!("row-{i}")).collect();
        let request = |op: &str, keys: Vec<String>| Request {
            version: protocol::VERSION,
            op: op.into(),
            partition: "test".into(),
            finalize: true,
            keys,
            ..Default::default()
        };
        let frame = |request: &Request| Frame::Owned(rmp_serde::to_vec_named(request).unwrap());
        let mut put = request("put", stored.clone());
        put.fields = vec![field(3)];
        let bytes: Vec<_> = (0..3).flat_map(|i| vec![7 + i; BYTES]).collect();
        service
            .prepare_frames(vec![frame(&put), Frame::Owned(bytes)])
            .unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = format!("ucx://{}", listener.local_addr().unwrap());
        let worker = thread::spawn(move || {
            let (socket, _) = listener.accept().unwrap();
            let mut connection = Connection::handshake_mode(socket, TIMEOUT, true, true).unwrap();
            let cache = Arc::new(BufferPool::new("test.pool", capacity));
            connection.payload_cache = Some(Arc::clone(&cache));
            let mut address = None;
            for _ in 0..6 {
                let packet = connection.receive_shared(TIMEOUT).unwrap().unwrap();
                let request: Request = rmp_serde::from_slice(&packet[0]).unwrap();
                connection.reply(&service, packet, &cache).unwrap();
                if request.op == "get_rma_column" && capacity > 0 {
                    let window = connection.payload_window.as_ref().unwrap();
                    assert_eq!(window.slots, 1);
                    assert_eq!(*address.get_or_insert(window.address()), window.address());
                    assert!(cache.reserve(capacity).is_none());
                    if capacity > BYTES {
                        assert!(cache.reserve(capacity - BYTES).is_some());
                    }
                }
            }
            drop(connection);
            if capacity > 0 {
                assert!(cache.reserve(capacity).is_some());
            }
        });
        let mut group = PeerGroup::connect(&[endpoint], TIMEOUT, BYTES).unwrap();
        let keys = vec![stored[2].clone(), stored[0].clone(), stored[2].clone()];
        let begun = group
            .call(
                0,
                vec![frame(&request("get_rma_begin", keys.clone()))],
                None,
            )
            .unwrap();
        let response: Response = rmp_serde::from_slice(&begun[0]).unwrap();
        let token = response.data.as_str().unwrap().to_string();
        group
            .call(0, vec![frame(&request("clear", stored))], None)
            .unwrap();
        let output = Arc::new(
            BatchOutput::new(keys.clone(), vec![field(3)], vec![(0, 1), (1, 2), (2, 3)]).unwrap(),
        );
        let requests = (0..3)
            .map(|row| {
                let mut get = request("get_rma_column", keys[row..row + 1].to_vec());
                get.select_fields = Some(vec!["value".into()]);
                get.read_lease = Some(token.clone());
                get.read_rows = Some(row..row + 1);
                OutputRequest {
                    endpoint: 0,
                    packet: vec![frame(&get)],
                    grant: output.begin(row, &get.keys).unwrap(),
                    context: trace::context(),
                    read_bytes: None,
                }
            })
            .collect();
        group
            .call_into(requests, None, &CopyExecutor::new(2).unwrap())
            .unwrap();
        assert_eq!(
            output.finish().unwrap(),
            vec![[vec![9; BYTES], vec![7; BYTES], vec![9; BYTES]].concat()]
        );
        if capacity > 0 {
            assert_eq!(KEY_UNPACKS.get(), 1);
        }
        let mut release = request("get_rma_release", vec![]);
        release.read_lease = Some(token);
        group.call(0, vec![frame(&release)], None).unwrap();
        worker.join().unwrap();
    }
}

#[test]
// Export retains the existing owner-local Arc<Channel>; this test never shares
// the context across threads or changes the production channel contract.
#[allow(clippy::arc_with_non_send_sync)]
fn source_exports_merge_adjacent_fields_without_exposing_unselected_bytes() {
    let channel = Arc::new(Channel::open_mode(true).unwrap());
    for canonical in [false, true] {
        // Two requested fields share one slab with an unrelated field. Old
        // input layouts remain valid; only the canonical one permits merging.
        let (bytes, a, b) = if canonical {
            (vec![1, 2, 3, 4, 90, 91], 0..2, 2..4)
        } else {
            (vec![3, 4, 90, 91, 1, 2], 4..6, 0..2)
        };
        let owner = Arc::new(bytes);
        let columns: Vec<_> = [("a", a), ("b", b)]
            .into_iter()
            .map(|(name, range)| ColumnReadLease {
                field: Field {
                    name: name.into(),
                    kind: "tensor".into(),
                    dtype: "uint8".into(),
                    shapes: vec![vec![2]].into(),
                    sizes: vec![2].into(),
                },
                ranges: vec![Frame::Shared {
                    owner: Arc::clone(&owner),
                    range,
                }],
                payload_bytes: 2,
            })
            .collect();
        let request: Request = serde_json::from_value(serde_json::json!({
            "version": protocol::VERSION, "op": "get_rma", "keys": ["row"]
        }))
        .unwrap();
        let (lease, descriptor) =
            export(&channel, &request, &columns.iter().collect::<Vec<_>>()).unwrap();
        assert_eq!(descriptor.regions.len(), if canonical { 1 } else { 2 });
        assert_eq!(
            descriptor.regions.iter().map(|r| r.length).sum::<usize>(),
            4
        );
        for (index, spans) in descriptor.payload.iter().enumerate() {
            let span = &spans[0];
            let region = &descriptor.regions[span.region];
            let start = region.address as usize - owner.as_ptr() as usize + span.offset;
            assert_eq!(
                &owner[start..start + span.length],
                if index == 0 { &[1, 2] } else { &[3, 4] }
            );
        }
        assert_eq!(lease.regions.len(), descriptor.regions.len());
        drop(lease);
    }
}

#[test]
fn failed_source_window_ack_closes_endpoint_before_releasing_cache_credit() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let endpoint = format!("ucx://{}", listener.local_addr().unwrap());
    let server = thread::spawn(move || {
        let (socket, _) = listener.accept().unwrap();
        let mut connection = Connection::handshake_mode(socket, TIMEOUT, true, true).unwrap();
        let cache = Arc::new(BufferPool::new("test.pool", BYTES));
        connection.payload_cache = Some(Arc::clone(&cache));
        let source = ColumnReadLease {
            field: field(1),
            ranges: vec![Frame::Shared {
                owner: Arc::new(vec![7; BYTES]),
                range: 0..BYTES,
            }],
            payload_bytes: BYTES,
        };
        let result = connection.send_export(
            &Request {
                keys: vec!["row".into()],
                ..Default::default()
            },
            &[&source],
        );
        assert!(
            result
                .unwrap_err()
                .contains("invalid RMA completion acknowledgement")
        );
        assert!(connection.payload_window.is_none());
        assert!(cache.reserve(BYTES).is_some());
        assert!(connection.send_bytes(&[1]).is_err());
    });
    let mut connection = Connection::connect_mode(&endpoint, TIMEOUT, BYTES, true).unwrap();
    let packet = connection.receive(TIMEOUT).unwrap().unwrap();
    let descriptor: Descriptor = rmp_serde::from_slice(&packet[0]).unwrap();
    assert_eq!(descriptor.regions.len(), 1);
    connection.send_bytes(&[0]).unwrap();
    server.join().unwrap();
}

fn field(rows: usize) -> Field {
    Field {
        name: "value".into(),
        kind: "tensor".into(),
        dtype: "uint8".into(),
        shapes: vec![vec![BYTES]; rows].into(),
        sizes: vec![BYTES; rows].into(),
    }
}

fn server(
    index: usize,
    gate: Option<mpsc::Receiver<()>>,
    malformed: bool,
    requests: usize,
) -> (String, mpsc::Sender<()>, thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let endpoint = format!("ucx://{}", listener.local_addr().unwrap());
    let (release, done) = mpsc::channel();
    let worker = thread::spawn(move || {
        let (socket, _) = listener.accept().unwrap();
        let mut connection = Connection::handshake_mode(socket, TIMEOUT, true, true).unwrap();
        let mut sources = vec![];
        for offset in 0..requests {
            let index = index + offset;
            let packet = connection.receive(TIMEOUT).unwrap().unwrap();
            assert_eq!(packet, vec![b"request".to_vec()]);
            let owner = Arc::new(vec![index as u8 + 7; BYTES]);
            let source = registered::RegisteredRegion::owned(
                Arc::clone(&connection.channel),
                owner,
                0..BYTES,
            )
            .unwrap();
            let buffer = source.send_buffer(0..BYTES).unwrap();
            let mut key = std::ptr::null_mut();
            let mut length = 0;
            check(unsafe {
                tq_ucx_region_pack(
                    connection.channel.as_ptr(),
                    buffer.region,
                    &mut key,
                    &mut length,
                )
            })
            .unwrap();
            let packed = unsafe { std::slice::from_raw_parts(key.cast::<u8>(), length) }.to_vec();
            unsafe { tq_ucx_key_release(key) };
            let descriptor = Descriptor {
                version: if malformed && offset + 1 == requests {
                    2
                } else {
                    1
                },
                response: Response {
                    keys: vec![format!("row-{index}")],
                    fields: vec![field(1)],
                    ..Default::default()
                },
                regions: vec![RegionDescriptor {
                    address: buffer.data as usize as u64,
                    length: BYTES,
                    key: rmpv::Value::Binary(packed),
                }],
                payload: vec![vec![SourceSpan {
                    region: 0,
                    offset: 0,
                    length: BYTES,
                }]],
            };
            if offset == 0
                && let Some(gate) = &gate
            {
                // The fast peer must finish a real window before this peer emits
                // even its counts frame. An all-descriptor barrier cannot pass.
                gate.recv_timeout(TIMEOUT)
                    .expect("ready peer blocked on delayed peer");
            }
            connection
                .send_frames(&[Frame::Owned(rmp_serde::to_vec_named(&descriptor).unwrap())])
                .unwrap();
            // A real source keeps progressing UCX while waiting for ACK. This is
            // also necessary for the local test transport's active-message path.
            let mut ack = [0];
            let status = connection.receive_bytes(&mut ack, TIMEOUT);
            if status == 0 {
                assert_eq!(ack, [0xd3]);
            }
            sources.push(source);
        }
        // Keep the export alive through client success or error/drain. These
        // raw test servers use an out-of-band lifetime gate, not product ACK.
        done.recv_timeout(TIMEOUT).unwrap();
        drop(sources);
    });
    (endpoint, release, worker)
}

#[test]
fn first_read_posts_before_second_window_registration_and_failure_drains() {
    const CREDIT: usize = 32769;
    for fail in [false, true] {
        let _reset = ResetGate;
        LAZY_MAP.with(|slot| *slot.borrow_mut() = Some((fail, vec![])));
        let (endpoint, release, worker) = server(0, None, false, 1);
        let mut group = PeerGroup::connect(&[endpoint], TIMEOUT, CREDIT).unwrap();
        let cache = Arc::new(BufferPool::new("test.pool", CREDIT));
        let buffers = [
            Vec::with_capacity(CREDIT / 2),
            Vec::with_capacity(CREDIT - CREDIT / 2),
        ];
        let addresses = buffers.each_ref().map(|buffer| buffer.as_ptr());
        for buffer in buffers {
            cache.recycle(buffer);
        }
        let keys = vec!["row-0".to_string()];
        let output =
            Arc::new(BatchOutput::new(keys.clone(), vec![field(1)], vec![(0, 1)]).unwrap());
        let result = group.call_into(
            vec![OutputRequest {
                endpoint: 0,
                packet: vec![Frame::Owned(b"request".to_vec())],
                grant: output.begin(0, &keys).unwrap(),
                context: trace::context(),
                read_bytes: None,
            }],
            Some(&cache),
            &CopyExecutor::new(2).unwrap(),
        );
        let (_, observed) = LAZY_MAP.with(|slot| slot.borrow_mut().take().unwrap());
        assert_eq!(observed.len(), 1);
        assert!(observed[0] > 0, "second map blocked the first native Read");
        if fail {
            assert!(matches!(result, Err(ReadError::Invalid(ref error))
                if error == "injected target registration failure"));
            assert!(output.finish().is_err());
        } else {
            result.unwrap();
            assert_eq!(output.finish().unwrap(), vec![vec![7; BYTES]]);
        }
        // Receive storage does not consume the payload cache, even on failure.
        let reclaimed = [cache.take(CREDIT / 2), cache.take(CREDIT - CREDIT / 2)];
        assert_eq!(
            reclaimed.each_ref().map(|buffer| buffer.as_ptr()),
            addresses
        );
        drop(group);
        release.send(()).unwrap();
        worker.join().unwrap();
    }
}

#[test]
fn staged_reads_retain_windows_until_owner_close_after_success_and_late_failure() {
    const CREDIT: usize = 32768;
    for malformed in [false, true] {
        let _reset = ResetGate;
        let (endpoint, release, worker) = server(0, None, malformed, 2);
        let mut group = PeerGroup::connect(&[endpoint], TIMEOUT, CREDIT).unwrap();
        let cache = Arc::new(BufferPool::new("test.pool", CREDIT));
        let copies = CopyExecutor::new(2).unwrap();
        let mut addresses = None;
        let mut retained = vec![];
        for index in 0..2 {
            let keys = vec![format!("row-{index}")];
            let output =
                Arc::new(BatchOutput::new(keys.clone(), vec![field(1)], vec![(0, 1)]).unwrap());
            let result = group.call_into(
                vec![OutputRequest {
                    endpoint: 0,
                    packet: vec![Frame::Owned(b"request".to_vec())],
                    grant: output.begin(0, &keys).unwrap(),
                    context: trace::context(),
                    read_bytes: None,
                }],
                Some(&cache),
                &copies,
            );
            if malformed && index == 1 {
                assert!(matches!(result, Err(ReadError::Invalid(_))));
                assert!(output.finish().is_err());
            } else {
                result.unwrap();
                let result = output.finish().unwrap();
                assert_eq!(result[0], vec![index as u8 + 7; BYTES]);
                retained.push(result);
            }
            assert_eq!(MAPPINGS.with(|slot| slot.borrow().len()), 2);
            assert_eq!(UNMAPPINGS.get(), 0);
            // PUT can still recycle its payload cache while receive windows
            // remain registered and user results remain independently readable.
            let buffers = [cache.take(CREDIT / 2), cache.take(CREDIT / 2)];
            let mut pointers: Vec<_> = buffers.iter().map(|b| b.as_ptr() as usize).collect();
            pointers.sort_unstable();
            assert_eq!(*addresses.get_or_insert(pointers.clone()), pointers);
            for buffer in buffers {
                assert!(buffer.is_empty());
                cache.recycle(buffer);
            }
        }
        drop(group);
        assert_eq!(UNMAPPINGS.get(), 2);
        release.send(()).unwrap();
        worker.join().unwrap();
        for (index, result) in retained.iter().enumerate() {
            assert_eq!(result[0], vec![index as u8 + 7; BYTES]);
        }
    }
}

#[test]
fn outputs_reuse_receive_windows_without_registering_final_allocations() {
    for row_bytes in [0, BYTES] {
        let _reset = ResetGate;
        let total = 4 * row_bytes;
        let field = |rows| Field {
            shapes: vec![vec![row_bytes]; rows].into(),
            sizes: vec![row_bytes; rows].into(),
            ..field(rows)
        };
        let keys: Vec<_> = (0..4).map(|i| format!("row-{i}")).collect();
        let request = |op: &str, keys: Vec<String>| Request {
            version: protocol::VERSION,
            op: op.into(),
            partition: "test".into(),
            keys,
            finalize: true,
            ..Default::default()
        };
        let frame = |request: &Request| Frame::Owned(rmp_serde::to_vec_named(request).unwrap());
        let service = Service::default();
        let mut put = request("put", keys.clone());
        put.fields = vec![field(4)];
        let expected: Vec<_> = (7..11).flat_map(|value| vec![value; row_bytes]).collect();
        service
            .prepare_frames(vec![frame(&put), Frame::Owned(expected.clone())])
            .unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = format!("ucx://{}", listener.local_addr().unwrap());
        let worker = thread::spawn(move || {
            let (socket, _) = listener.accept().unwrap();
            let mut connection = Connection::handshake_mode(socket, TIMEOUT, true, true).unwrap();
            let cache = BufferPool::new("test.pool", total);
            for _ in 0..4 {
                let packet = connection.receive_shared(TIMEOUT).unwrap().unwrap();
                connection.reply(&service, packet, &cache).unwrap();
            }
        });
        let mut group = PeerGroup::connect(&[endpoint], TIMEOUT, 2 * total.max(1)).unwrap();
        let copies = CopyExecutor::new(2).unwrap();
        let mut retained = vec![];
        let mut registered = 0;
        for order in [vec![0, 1, 2, 3], vec![2, 0, 3, 1]] {
            let cache = Arc::new(BufferPool::new("test.pool", total));
            for _ in 0..2 {
                let output = Arc::new(
                    BatchOutput::mapped(
                        keys.clone(),
                        vec![field(4)],
                        vec![(0, 4)],
                        Some(order.clone()),
                    )
                    .unwrap(),
                );
                let selected: Vec<_> = order.iter().map(|&i| keys[i].clone()).collect();
                group
                    .call_into(
                        vec![OutputRequest {
                            endpoint: 0,
                            packet: vec![frame(&request("get_rma", selected.clone()))],
                            grant: output.begin(0, &selected).unwrap(),
                            context: trace::context(),
                            read_bytes: None,
                        }],
                        Some(&cache),
                        &copies,
                    )
                    .unwrap();
                let mapped = MAPPINGS.with(|slot| std::mem::take(&mut *slot.borrow_mut()));
                assert!(mapped.iter().all(|&bytes| bytes == total));
                registered += mapped.len();
                assert!(registered <= 2);
                assert_eq!(UNMAPPINGS.get(), 0);
                retained.push(output.finish().unwrap());
            }
        }
        drop(group);
        assert_eq!(registered, if total == 0 { 0 } else { 2 });
        assert_eq!(UNMAPPINGS.get(), registered);
        worker.join().unwrap();
        for result in retained {
            assert_eq!(result, vec![expected.clone()]);
        }
    }
}

fn delayed_peer(malformed: bool, credit: Option<usize>) {
    let keys = vec!["row-0".to_string(), "row-1".to_string()];
    let output =
        Arc::new(BatchOutput::new(keys.clone(), vec![field(2)], vec![(0, 1), (1, 2)]).unwrap());
    let (completed, gate) = mpsc::channel();
    FIRST_WINDOW.with(|slot| *slot.borrow_mut() = Some((completed, Arc::clone(&output))));
    let _reset = ResetGate;
    let servers = [
        server(0, None, false, 1),
        server(1, Some(gate), malformed, 1),
    ];
    let endpoints: Vec<_> = servers.iter().map(|s| s.0.clone()).collect();
    let mut group = PeerGroup::connect(&endpoints, TIMEOUT, 128).unwrap();
    let requests = (0..2)
        .map(|index| OutputRequest {
            endpoint: index,
            packet: vec![Frame::Owned(b"request".to_vec())],
            grant: output.begin(index, &keys[index..index + 1]).unwrap(),
            context: trace::context(),
            read_bytes: credit.map(|bytes| std::num::NonZeroUsize::new(bytes).unwrap()),
        })
        .collect();
    let result = group.call_into(
        requests,
        None,
        &crate::copy_executor::CopyExecutor::new(2).unwrap(),
    );
    let gate_consumed = FIRST_WINDOW.with(|slot| slot.borrow().is_none());
    // Failed owners cannot be reused by the product RPC worker. Drop it before
    // allowing the raw servers to release any remotely accessible memory.
    drop(group);
    for (_, release, _) in &servers {
        let _ = release.send(());
    }
    for (_, _, worker) in servers {
        worker.join().unwrap();
    }
    assert!(gate_consumed, "no native Read window completed");
    if malformed {
        assert!(matches!(result, Err(ReadError::Invalid(ref message))
            if message == "unsupported RMA descriptor version"));
        assert!(output.finish().is_err(), "partially filled output escaped");
    } else {
        result.unwrap();
        let (limit, peak, bytes) = COMPLETION.with(|slot| slot.borrow_mut().take().unwrap());
        assert_eq!(limit, credit.unwrap_or(128).min(128));
        assert!(
            peak > 0 && peak <= limit,
            "native Read exceeded group credit"
        );
        assert_eq!(bytes, 2 * BYTES);
        let expected: Vec<_> = [vec![7; BYTES], vec![8; BYTES]].concat();
        assert_eq!(output.finish().unwrap(), vec![expected]);
    }
}

#[test]
fn ready_peer_reads_before_delayed_peer_descriptor() {
    delayed_peer(false, None);
}

#[test]
fn late_invalid_peer_never_publishes_early_read_output() {
    delayed_peer(true, None);
}

#[test]
fn group_admission_credit_bounds_both_peers_and_split_reads() {
    delayed_peer(false, Some(37));
}

#[test]
fn reduced_credit_still_drains_after_late_peer_failure() {
    delayed_peer(true, Some(37));
}

#[test]
fn late_peer_failure_joins_cpu_copy_before_unmapping_its_source() {
    let (started, copying) = mpsc::channel();
    let (release, resume) = mpsc::channel();
    let (failure, failed) = mpsc::channel();
    let active = Arc::new(AtomicBool::new(true));
    COPY_GATE.with(|slot| {
        *slot.borrow_mut() = Some(CopyGate {
            started,
            release: resume,
            active: Arc::clone(&active),
            fail: false,
        })
    });
    READ_ERROR.with(|slot| *slot.borrow_mut() = Some(failure));
    COPYING.with(|slot| *slot.borrow_mut() = Some(Arc::clone(&active)));
    let witness = thread::spawn(move || {
        copying.recv_timeout(TIMEOUT).unwrap();
        failed.recv_timeout(TIMEOUT).unwrap();
        assert!(active.load(Ordering::Acquire));
        release.send(()).unwrap();
    });
    delayed_peer(true, Some(37));
    witness.join().unwrap();
}

#[test]
fn fast_peer_advances_requests_while_another_descriptor_is_pending() {
    for (malformed, credit) in [(false, 73), (true, 73), (false, 3 * BYTES)] {
        let _reset = ResetGate;
        let keys: Vec<_> = (0..3).map(|i| format!("row-{i}")).collect();
        let output = Arc::new(
            BatchOutput::new(keys.clone(), vec![field(3)], vec![(0, 1), (1, 2), (2, 3)]).unwrap(),
        );
        let (completed, gate) = mpsc::channel();
        PEER_ACKS.with(|slot| *slot.borrow_mut() = Some((0, 2, completed)));
        let servers = [
            server(0, None, false, 2),
            server(2, Some(gate), malformed, 1),
        ];
        let endpoints: Vec<_> = servers.iter().map(|s| s.0.clone()).collect();
        let mut group = PeerGroup::connect(&endpoints, TIMEOUT, credit).unwrap();
        let requests = (0..3)
            .map(|row| OutputRequest {
                endpoint: usize::from(row == 2),
                packet: vec![Frame::Owned(b"request".to_vec())],
                grant: output.begin(row, &keys[row..row + 1]).unwrap(),
                context: trace::context(),
                read_bytes: None,
            })
            .collect();
        let result = group.call_into(requests, None, &CopyExecutor::new(2).unwrap());
        drop(group);
        for (_, release, _) in &servers {
            let _ = release.send(());
        }
        for (_, _, worker) in servers {
            worker.join().unwrap();
        }
        assert!(PEER_ACKS.with(|slot| slot.borrow().is_none()));
        if malformed {
            assert!(result.is_err());
            assert!(output.finish().is_err());
        } else {
            result.unwrap();
            assert_eq!(
                output.finish().unwrap(),
                vec![[vec![7; BYTES], vec![8; BYTES], vec![9; BYTES]].concat()]
            );
            let (limit, peak, bytes) = COMPLETION.with(|slot| slot.borrow().unwrap());
            assert_eq!(limit, credit);
            assert!(peak <= credit);
            assert_eq!(bytes, 3 * BYTES);
        }
    }
}

#[test]
fn reused_remote_key_honors_changed_extent_on_the_same_peer() {
    for credit in [73, 3 * BYTES] {
        let _reset = ResetGate;
        let keys: Vec<_> = (0..3).map(|i| format!("row-{i}")).collect();
        let output = Arc::new(
            BatchOutput::new(keys.clone(), vec![field(3)], vec![(0, 1), (1, 2), (2, 3)]).unwrap(),
        );
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = format!("ucx://{}", listener.local_addr().unwrap());
        let (release, done) = mpsc::channel();
        let server = thread::spawn(move || {
            let (socket, _) = listener.accept().unwrap();
            let mut connection = Connection::handshake_mode(socket, TIMEOUT, true, true).unwrap();
            let source = registered::RegisteredRegion::owned(
                Arc::clone(&connection.channel),
                Arc::new([vec![7; BYTES], vec![9; BYTES]].concat()),
                0..2 * BYTES,
            )
            .unwrap();
            let buffer = source.send_buffer(0..2 * BYTES).unwrap();
            let mut key = std::ptr::null_mut();
            let mut length = 0;
            check(unsafe {
                tq_ucx_region_pack(
                    connection.channel.as_ptr(),
                    buffer.region,
                    &mut key,
                    &mut length,
                )
            })
            .unwrap();
            let packed = unsafe { std::slice::from_raw_parts(key.cast::<u8>(), length) }.to_vec();
            unsafe { tq_ucx_key_release(key) };
            for row in 0..3 {
                assert_eq!(
                    connection.receive(TIMEOUT).unwrap().unwrap(),
                    vec![b"request".to_vec()]
                );
                let offset = if row == 2 { BYTES } else { 0 };
                let descriptor = Descriptor {
                    version: 1,
                    response: Response {
                        keys: vec![format!("row-{row}")],
                        fields: vec![field(1)],
                        ..Default::default()
                    },
                    regions: vec![RegionDescriptor {
                        address: buffer.data as usize as u64,
                        length: offset + BYTES,
                        key: rmpv::Value::Binary(packed.clone()),
                    }],
                    payload: vec![vec![SourceSpan {
                        region: 0,
                        offset,
                        length: BYTES,
                    }]],
                };
                connection
                    .send_frames(&[Frame::Owned(rmp_serde::to_vec_named(&descriptor).unwrap())])
                    .unwrap();
                let mut ack = [0];
                check(connection.receive_bytes(&mut ack, TIMEOUT)).unwrap();
                assert_eq!(ack, [0xd3]);
            }
            done.recv_timeout(TIMEOUT).unwrap();
            drop(source);
        });
        let mut group = PeerGroup::connect(&[endpoint], TIMEOUT, credit).unwrap();
        let requests = (0..3)
            .map(|row| OutputRequest {
                endpoint: 0,
                packet: vec![Frame::Owned(b"request".to_vec())],
                grant: output.begin(row, &keys[row..row + 1]).unwrap(),
                context: trace::context(),
                read_bytes: None,
            })
            .collect();
        group
            .call_into(requests, None, &CopyExecutor::new(2).unwrap())
            .unwrap();
        assert_eq!(KEY_UNPACKS.get(), 2);
        assert_eq!(
            output.finish().unwrap(),
            vec![[vec![7; BYTES], vec![7; BYTES], vec![9; BYTES]].concat()]
        );
        drop(group);
        release.send(()).unwrap();
        server.join().unwrap();
    }
}

#[test]
fn repeated_peer_reads_share_registration_and_fail_atomically() {
    for (malformed, credit) in [(false, 73), (true, 73), (false, 3 * BYTES)] {
        let _reset = ResetGate;
        MAPPINGS.with(|slot| slot.borrow_mut().clear());
        let keys: Vec<_> = (0..3).map(|i| format!("row-{i}")).collect();
        let output = Arc::new(
            BatchOutput::new(keys.clone(), vec![field(3)], vec![(0, 1), (1, 2), (2, 3)]).unwrap(),
        );
        let (endpoint, release, worker) = server(0, None, malformed, 3);
        let mut group = PeerGroup::connect(&[endpoint], TIMEOUT, credit).unwrap();
        let requests = (0..3)
            .map(|index| OutputRequest {
                endpoint: 0,
                packet: vec![Frame::Owned(b"request".to_vec())],
                grant: output.begin(index, &keys[index..index + 1]).unwrap(),
                context: trace::context(),
                read_bytes: std::num::NonZeroUsize::new(credit),
            })
            .collect();
        let result = group.call_into(
            requests,
            None,
            &crate::copy_executor::CopyExecutor::new(2).unwrap(),
        );
        drop(group);
        release.send(()).unwrap();
        worker.join().unwrap();
        MAPPINGS.with(|slot| {
            let bytes = credit;
            let expected: Vec<_> = [bytes / 2, bytes - bytes / 2]
                .into_iter()
                .filter(|&n| n > 0)
                .collect();
            let mapped = slot.borrow();
            // A completed copy can return the first slot before the next
            // request needs the second. Only slots actually used are mapped.
            assert!(!mapped.is_empty() && mapped.len() <= expected.len());
            assert_eq!(*mapped, expected[..mapped.len()]);
        });
        if malformed {
            assert!(result.is_err());
            assert!(
                output.finish().is_err(),
                "an earlier wave published partial output"
            );
        } else {
            result.unwrap();
            assert_eq!(
                output.finish().unwrap(),
                vec![[vec![7; BYTES], vec![8; BYTES], vec![9; BYTES]].concat()]
            );
        }
    }
}

#[test]
fn next_wave_reads_before_output_copy_finishes_and_late_failure_drains() {
    for (fail, missing_source) in [(false, false), (true, false), (false, true)] {
        let _reset = ResetGate;
        let service = Service::default();
        let keys: Vec<_> = (0..3).map(|i| format!("row-{i}")).collect();
        let request = |op: &str, keys: Vec<String>| Request {
            version: protocol::VERSION,
            op: op.into(),
            partition: "test".into(),
            keys,
            finalize: true,
            ..Default::default()
        };
        let frame = |request: &Request| Frame::Owned(rmp_serde::to_vec_named(request).unwrap());
        let mut put = request("put", keys.clone());
        put.fields = vec![field(3)];
        let expected: Vec<_> = (0..3).flat_map(|i| vec![7 + i; BYTES]).collect();
        service
            .prepare_frames(vec![frame(&put), Frame::Owned(expected.clone())])
            .unwrap();
        let output = Arc::new(
            BatchOutput::new(keys.clone(), vec![field(3)], vec![(0, 1), (1, 2), (2, 3)]).unwrap(),
        );
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = format!("ucx://{}", listener.local_addr().unwrap());
        let worker = thread::spawn(move || {
            let (socket, _) = listener.accept().unwrap();
            let mut connection = Connection::handshake_mode(socket, TIMEOUT, true, true).unwrap();
            let cache = Arc::new(BufferPool::new("test.pool", BYTES));
            connection.payload_cache = Some(Arc::clone(&cache));
            let mut address = None;
            for index in 0..3 {
                let packet = match connection.receive_shared(TIMEOUT) {
                    Ok(Some(packet)) => packet,
                    Err(_) if fail => break,
                    Err(error) => panic!("source request failed: {error}"),
                    Ok(None) => panic!("source request timed out"),
                };
                if missing_source && index == 2 {
                    let get: Request = rmp_serde::from_slice(&packet[0]).unwrap();
                    service
                        .prepare_frames(vec![frame(&request("clear", get.keys))])
                        .unwrap();
                }
                let result = connection.reply(&service, packet, &cache);
                if result.is_err() {
                    assert!(fail, "source failed before copies drained: {result:?}");
                    break;
                }
                let window = connection.payload_window.as_ref().unwrap();
                assert_eq!(*address.get_or_insert(window.address()), window.address());
            }
            drop(connection);
            assert!(cache.reserve(BYTES).is_some());
        });
        let mut group = PeerGroup::connect(&[endpoint], TIMEOUT, 2 * BYTES).unwrap();
        let (started, copying) = mpsc::channel();
        let (release, resume) = mpsc::channel();
        let (next_read, read_ahead) = mpsc::channel();
        // A request may span both slots. Require two complete requests while
        // the first copy is held, not just two windows from the same request.
        PEER_ACKS.with(|slot| *slot.borrow_mut() = Some((0, 2, next_read)));
        let (failure, failed) = mpsc::channel();
        if missing_source {
            READ_ERROR.with(|slot| *slot.borrow_mut() = Some(failure));
        }
        let active = Arc::new(AtomicBool::new(true));
        COPY_GATE.with(|slot| {
            *slot.borrow_mut() = Some(CopyGate {
                started,
                release: resume,
                active: Arc::clone(&active),
                fail,
            })
        });
        COPYING.with(|slot| *slot.borrow_mut() = Some(Arc::clone(&active)));
        let observed = Arc::clone(&output);
        let witness = thread::spawn(move || {
            copying.recv_timeout(TIMEOUT).unwrap();
            read_ahead
                .recv_timeout(TIMEOUT)
                .expect("next Read waited for the previous output copy");
            if missing_source {
                failed.recv_timeout(TIMEOUT).unwrap();
            }
            assert!(active.load(Ordering::Acquire));
            assert!(
                observed.finish().is_err(),
                "pending copy published an output"
            );
            release.send(()).unwrap();
        });
        let requests = (0..3)
            .map(|row| {
                let get = request("get_rma", keys[row..row + 1].to_vec());
                OutputRequest {
                    endpoint: 0,
                    packet: vec![frame(&get)],
                    grant: output.begin(row, &get.keys).unwrap(),
                    context: trace::context(),
                    read_bytes: None,
                }
            })
            .collect();
        let result = group.call_into(requests, None, &CopyExecutor::new(2).unwrap());
        drop(group);
        witness.join().unwrap();
        worker.join().unwrap();
        if fail {
            assert!(matches!(result, Err(ReadError::Invalid(ref message))
                if message == "injected output copy failure"));
            assert!(output.finish().is_err());
        } else if missing_source {
            assert!(matches!(result, Err(ReadError::Response(_))));
            assert!(output.finish().is_err());
        } else {
            result.unwrap();
            assert_eq!(output.finish().unwrap(), vec![expected]);
        }
    }
}
