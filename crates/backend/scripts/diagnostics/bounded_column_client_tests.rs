// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::transport::Server;
use std::{sync::mpsc, thread};

fn configured_service(capacity: usize) -> Arc<Service> {
    let service = Arc::new(Service::default());
    assert!(
        service
            .column_groups
            .set(Registry::new(capacity, 4, 65536, 16, Duration::from_secs(30)).unwrap())
            .is_ok()
    );
    service
}

fn pool(backend: &str, endpoint: String, owners: usize) -> Arc<client::Client> {
    let mode = if backend == "ucx" && crate::transport::direct_rma_enabled().unwrap() {
        "ucx-rma"
    } else {
        backend
    };
    Arc::new(
        client::Client::new(
            mode.into(),
            endpoint,
            owners,
            Duration::from_secs(5),
            4,
            Some(Arc::new(crate::buffers::BufferPool::new(
                "test.column.snapshot",
                32,
            ))),
            16,
        )
        .unwrap(),
    )
}

fn assert_released(service: &Service) {
    let registry = service.column_groups.get().unwrap();
    assert_eq!(registry.payload.usage().unwrap(), (0, 0));
    assert_eq!(registry.metadata.usage().unwrap(), (0, 0));
    assert!(registry.active.lock().unwrap().is_empty());
}

fn ordinary(peer: &client::Client, request: &Request) -> Vec<Vec<u8>> {
    peer.call([rmp_serde::to_vec_named(request).unwrap()])
        .unwrap()
}

fn pooled_success_and_cancellation(backend: &str) {
    let service = configured_service(64);
    let server = Server::with_service(backend, service.clone()).unwrap();
    let peer = pool(backend, server.endpoint.clone(), 2);
    peer.prepare_connections().unwrap();
    let budget = Budget::new(32, 2, 5.0).unwrap();
    let copies = CopyExecutor::new(2).unwrap();
    let original = request(&[vec![2; 2], vec![3; 2], vec![0; 2]]);
    let mut get = original.clone();
    get.op = "get".into();
    get.fields.clear();
    get.tags = None;
    let mut upload = Upload::begin(peer.clone(), original.clone(), 16, 16, &budget).unwrap();
    assert_eq!(budget.usage().unwrap(), (16, 1));
    let mut a = vec![1u8; 4];
    let mut b = vec![2u8; 6];
    let snapshot = upload.snapshot(&[&a, &b, &[]], &copies).unwrap();
    a.fill(9);
    b.fill(9);
    upload.submit(snapshot, 6).unwrap(); // Several fields across pooled Part RPCs.
    assert!(
        rmp_serde::from_slice::<Response>(&ordinary(&peer, &get)[0])
            .unwrap()
            .error
            .is_some()
    );
    let response = upload.finish().unwrap();
    assert_eq!(response.keys, original.keys);
    assert_eq!(response.tags, original.tags.clone().unwrap());
    assert_eq!(budget.usage().unwrap(), (0, 0));
    assert_released(&service);
    let values = ordinary(&peer, &get);
    assert_eq!(values[1], [1; 4]);
    assert_eq!(values[2], [2; 6]);
    assert!(values[3].is_empty());
    // Neither explicit cancellation nor unwinding an unfinished upload commits.
    for explicit in [true, false] {
        let mut replacement =
            Upload::begin(peer.clone(), original.clone(), 16, 16, &budget).unwrap();
        let snapshot = replacement.snapshot(&[&a, &b, &[]], &copies).unwrap();
        replacement.submit(snapshot, 6).unwrap();
        if explicit {
            replacement.abort().unwrap();
        } else {
            drop(replacement);
        }
        assert_eq!(budget.usage().unwrap(), (0, 0));
        assert_released(&service);
        let values = ordinary(&peer, &get);
        assert_eq!(values[1], [1; 4]);
        assert_eq!(values[2], [2; 6]);
    }
    // CLEAR is issued only after every successful/aborted upload has completed.
    get.op = "clear".into();
    assert!(
        rmp_serde::from_slice::<Response>(&ordinary(&peer, &get)[0])
            .unwrap()
            .error
            .is_none()
    );
    get.op = "exists".into();
    assert_eq!(
        rmp_serde::from_slice::<Response>(&ordinary(&peer, &get)[0])
            .unwrap()
            .data,
        protocol::map([])
    );
    peer.close();
}

fn invalid_payloads_cancel_without_publication(backend: &str) {
    let service = configured_service(64);
    let server = Server::with_service(backend, service.clone()).unwrap();
    let peer = pool(backend, server.endpoint.clone(), 2);
    let budget = Budget::new(16, 1, 5.0).unwrap();
    let copies = CopyExecutor::new(2).unwrap();
    for failure in 0..6 {
        let mut upload = Upload::begin(
            peer.clone(),
            request(&[vec![2; 2], vec![3; 2], vec![0; 2]]),
            16,
            16,
            &budget,
        )
        .unwrap();
        assert!(Upload::begin(peer.clone(), request(&[vec![1; 2]]), 4, 16, &budget).is_err());
        match failure {
            0 => assert!(upload.snapshot(&[&[1; 4], &[2; 5], &[]], &copies).is_err()),
            1 => assert!(
                upload
                    .submit(vec![vec![1; 4].into(), vec![2; 5].into(), vec![].into()], 6)
                    .is_err()
            ),
            2 => assert!(
                upload
                    .submit(vec![vec![1; 4].into(), vec![2; 6].into(), vec![].into()], 5)
                    .is_err()
            ),
            3 => {
                let mut extra = Vec::with_capacity(32);
                extra.extend_from_slice(&[1; 4]);
                assert!(
                    upload
                        .submit(vec![extra.into(), vec![2; 6].into(), vec![].into()], 6)
                        .is_err()
                );
            }
            4 => {
                upload
                    .submit(vec![vec![1; 4].into(), vec![2; 6].into(), vec![].into()], 6)
                    .unwrap();
                assert!(upload.submit(vec![], 6).is_err());
                // A rejected second method call must not change the valid first upload.
                upload.abort().unwrap();
                assert_released(&service);
                continue;
            }
            _ => {} // finish without any payload is rejected too.
        }
        assert!(upload.finish().is_err());
        assert_eq!(budget.usage().unwrap(), (0, 0));
        assert_released(&service);
        assert!(service.partitions.read().unwrap().is_empty());
    }
    peer.close();
}

#[test]
fn zmq_pooled_column_upload_preserves_completion_ownership_and_cancel() {
    pooled_success_and_cancellation("zmq");
    invalid_payloads_cancel_without_publication("zmq");
}

#[cfg(feature = "ucx")]
#[test]
fn ucx_pooled_column_upload_preserves_completion_ownership_and_cancel() {
    pooled_success_and_cancellation("ucx");
    invalid_payloads_cancel_without_publication("ucx");
}

fn mock_socket() -> (zmq::Context, zmq::Socket, String) {
    let context = zmq::Context::new();
    let socket = context.socket(zmq::REP).unwrap();
    socket.set_linger(0).unwrap();
    socket.set_rcvtimeo(5000).unwrap();
    socket.set_sndtimeo(5000).unwrap();
    socket.bind("tcp://127.0.0.1:*").unwrap();
    let endpoint = socket.get_last_endpoint().unwrap().unwrap();
    (context, socket, endpoint)
}

fn send(socket: &zmq::Socket, response: Vec<Frame>) {
    socket
        .send_multipart(response.iter().map(|f| f.as_ref()), 0)
        .unwrap();
}

fn failed_parts(pre_drain: bool) {
    let (_context, socket, endpoint) = mock_socket();
    let peer = pool("zmq", endpoint, 1);
    let service = configured_service(32);
    let service_for_peer = service.clone();
    let budget = Budget::new(8, 1, 5.0).unwrap();
    let (stage_tx, stage_rx) = mpsc::channel();
    let (part_tx, part_rx) = mpsc::channel();
    let (abort_tx, abort_rx) = mpsc::channel();
    let server = thread::spawn(move || {
        let service = service_for_peer;
        let begin = socket.recv_multipart(0).unwrap();
        send(&socket, service.handle(begin, None));
        for index in 0..3 {
            let packet = socket.recv_multipart(0).unwrap();
            let header: Header = rmp_serde::from_slice(&packet[0]).unwrap();
            assert!(
                matches!(header.command, Command::Part { first_field, .. } if first_field == index)
            );
            if index == 2 {
                stage_tx.send("last-part").unwrap();
                part_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            }
            if index == 1 {
                send(&socket, protocol::error("injected part failure"));
            } else {
                send(&socket, service.handle(packet, None));
            }
        }
        let abort = socket.recv_multipart(0).unwrap();
        let header: Header = rmp_serde::from_slice(&abort[0]).unwrap();
        assert!(matches!(header.command, Command::Abort { .. }));
        stage_tx.send("abort").unwrap();
        abort_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        send(&socket, service.handle(abort, None));
    });
    let mut upload =
        Upload::begin(peer.clone(), request(&vec![vec![1; 2]; 3]), 8, 16, &budget).unwrap();
    let frames = upload
        .snapshot(&[&[1; 2], &[2; 2], &[3; 2]], &CopyExecutor::new(2).unwrap())
        .unwrap();
    upload.submit(frames, 2).unwrap();
    let (done_tx, done_rx) = mpsc::channel();
    let worker = thread::spawn(move || {
        if pre_drain {
            assert!(
                upload
                    .drain()
                    .err()
                    .unwrap()
                    .contains("injected part failure")
            );
        }
        done_tx.send(upload.finish()).unwrap();
    });
    for (stage, release) in [("last-part", part_tx), ("abort", abort_tx)] {
        assert_eq!(
            stage_rx.recv_timeout(Duration::from_secs(5)).unwrap(),
            stage
        );
        assert!(done_rx.recv_timeout(Duration::from_millis(20)).is_err());
        assert_eq!(budget.usage().unwrap(), (8, 1));
        release.send(()).unwrap();
    }
    assert!(
        done_rx
            .recv_timeout(Duration::from_secs(5))
            .unwrap()
            .err()
            .unwrap()
            .contains("injected part failure")
    );
    worker.join().unwrap();
    server.join().unwrap();
    assert_eq!(budget.usage().unwrap(), (0, 0));
    assert_released(&service);
    assert!(service.partitions.read().unwrap().is_empty());
    peer.close();
}

#[test]
fn failed_part_drains_later_parts_and_waits_for_abort_before_returning_credit() {
    failed_parts(false);
    failed_parts(true);
}

#[test]
fn rejected_commit_response_is_not_retried_and_does_not_claim_rollback() {
    let (_context, socket, endpoint) = mock_socket();
    let peer = pool("zmq", endpoint, 1);
    let service = configured_service(32);
    let service_for_peer = service.clone();
    let server = thread::spawn(move || {
        let service = service_for_peer;
        for phase in ["begin", "part", "commit", "abort"] {
            let packet = socket.recv_multipart(0).unwrap();
            let header: Header = rmp_serde::from_slice(&packet[0]).unwrap();
            let actual = match header.command {
                Command::Begin { .. } => "begin",
                Command::Part { .. } => "part",
                Command::Commit { .. } => "commit",
                Command::Abort { .. } => "abort",
            };
            assert_eq!(actual, phase);
            let actual_reply = service.handle(packet, None);
            if phase == "commit" {
                send(&socket, protocol::error("completion response unavailable"));
            } else {
                send(&socket, actual_reply);
            }
        }
    });
    let budget = Budget::new(8, 1, 5.0).unwrap();
    let mut upload = Upload::begin(peer.clone(), request(&[vec![2; 2]]), 8, 16, &budget).unwrap();
    upload.submit(vec![vec![7; 4].into()], 4).unwrap();
    assert!(
        upload
            .finish()
            .err()
            .unwrap()
            .contains("completion response unavailable")
    );
    server.join().unwrap();
    assert_eq!(budget.usage().unwrap(), (0, 0));
    assert_released(&service);
    let part = service.partitions.read().unwrap()["p"].clone();
    assert_eq!(
        part.read().unwrap().storage.usage().logical_payload_bytes,
        4
    );
    peer.close();
}

fn upload_above_packet_limit(backend: &str) {
    let column_bytes = 96 * 1024 * 1024;
    let total = 3 * column_bytes;
    assert!(total > protocol::MAX_BYTES);
    let service = Arc::new(Service::default());
    assert!(
        service
            .column_groups
            .set(
                Registry::new(
                    total,
                    1,
                    65536,
                    protocol::MAX_BYTES / 2,
                    Duration::from_secs(30)
                )
                .unwrap()
            )
            .is_ok()
    );
    let server = Server::with_service(backend, service.clone()).unwrap();
    let peer = pool(backend, server.endpoint.clone(), 2);
    let budget = Budget::new(total, 1, 5.0).unwrap();
    let request = request(&vec![vec![column_bytes / 2; 2]; 3]);
    let mut upload = Upload::begin(
        peer.clone(),
        request.clone(),
        total,
        protocol::MAX_BYTES / 2,
        &budget,
    )
    .unwrap();
    let sources: Vec<_> = (1..=3).map(|value| vec![value; column_bytes]).collect();
    let views: Vec<_> = sources.iter().map(Vec::as_slice).collect();
    let snapshot = upload
        .snapshot(&views, &CopyExecutor::new(4).unwrap())
        .unwrap();
    drop(views);
    drop(sources);
    upload.submit(snapshot, protocol::MAX_BYTES / 2).unwrap();
    upload.drain().unwrap();
    assert!(service.partitions.read().unwrap().is_empty());
    assert_eq!(budget.usage().unwrap(), (total, 1));
    upload.finish().unwrap();
    assert_eq!(budget.usage().unwrap(), (0, 0));
    assert_released(&service);
    let partition = service.partitions.read().unwrap()["p"].clone();
    let usage = partition.read().unwrap().storage.usage();
    assert_eq!(usage.logical_payload_bytes, total);
    assert_eq!(usage.retained_payload_bytes, total);
    assert_eq!(usage.slabs, 3);
    for field in 0..3 {
        let mut get = request.clone();
        get.op = "get".into();
        get.fields.clear();
        get.tags = None;
        get.select_fields = Some(vec![format!("f{field}")]);
        let values = ordinary(&peer, &get);
        assert_eq!(values[1].len(), column_bytes);
        assert!(values[1].iter().all(|&value| value == field + 1));
    }
    let mut clear = request;
    clear.op = "clear".into();
    clear.fields.clear();
    clear.tags = None;
    assert!(
        rmp_serde::from_slice::<Response>(&ordinary(&peer, &clear)[0])
            .unwrap()
            .error
            .is_none()
    );
    assert_eq!(
        partition
            .read()
            .unwrap()
            .storage
            .usage()
            .retained_payload_bytes,
        0
    );
    peer.close();
}

#[test]
fn zmq_upload_spans_real_packet_cap_without_extra_payload_copy_or_early_commit() {
    upload_above_packet_limit("zmq");
}

#[cfg(feature = "ucx")]
#[test]
fn ucx_upload_spans_real_packet_cap_without_extra_payload_copy_or_early_commit() {
    upload_above_packet_limit("ucx");
}
