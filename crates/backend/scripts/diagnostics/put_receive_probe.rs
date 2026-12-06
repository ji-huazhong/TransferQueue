// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

// Test-only PUT receive control. Reuses the production window/copy/drain path.
// No environment variable in this file changes the release library.
use std::{path::Path, sync::atomic::AtomicUsize, time::Instant};

fn receive_staged(
    connection: &mut Connection,
    layout: Layout,
    copies: &CopyExecutor,
) -> Result<Vec<Frame>> {
    let total = layout.logical.iter().skip(1).try_fold(0usize, |n, &size| {
        n.checked_add(size).ok_or("staged receive overflow")
    })?;
    if total == 0 {
        return connection.receive_shared_layout(layout);
    }
    if connection.window_bytes == 0
        || layout.wire.iter().skip(1).any(|&n| n > connection.window_bytes)
    {
        return Err("probe message exceeds negotiated receive window".into());
    }
    let mut header = vec![0; layout.wire[0]];
    check(connection.receive_bytes(&mut header, connection.timeout))?;
    let mut bytes = Vec::<u8>::new();
    bytes.try_reserve_exact(total).map_err(|e| e.to_string())?;
    connection.receive_output(
        &layout.wire[1..],
        vec![&mut bytes.spare_capacity_mut()[..total]],
        copies,
    )?;
    // SAFETY: exact receive lengths and exclusive, exhaustive output slices;
    // receive_output joins every copy and drains every DMA before returning.
    // Failure returns above while Vec length remains zero. No partial publish.
    unsafe { bytes.set_len(total) };
    let mut packet = vec![Frame::Owned(header)];
    packet.extend(Frame::split_payload(bytes, &layout.logical[1..])?);
    Ok(packet)
}

#[derive(Default)]
struct Counters {
    payload: AtomicUsize,
    packets: AtomicUsize,
    windows: AtomicUsize,
    sessions: AtomicUsize,
}

// Both controls use this same bounded listener, service and reply path. Only
// incoming payload preparation differs; Python callbacks are outside the probe.
fn server(staged: bool, ready: &Path, stop: &Path, receipt: &Path) -> Result<()> {
    const WORKERS: usize = 16;
    const WINDOW: usize = 8 * 1024 * 1024;
    let listener = TcpListener::bind("0.0.0.0:0").map_err(|e| e.to_string())?;
    listener.set_nonblocking(true).map_err(|e| e.to_string())?;
    let endpoint = format!("ucx://{}", listener.local_addr().map_err(|e| e.to_string())?);
    let service = Arc::new(Service::default());
    let buffers = Arc::new(BufferPool::new("storage.buffer_pool", 256 * 1024 * 1024));
    let copies = Arc::new(CopyExecutor::new(32)?);
    let counters = Arc::new(Counters::default());
    let stopping = Arc::new(AtomicBool::new(false));
    let mut sessions: Vec<JoinHandle<()>> = vec![];
    // Do not create the copy pool or registered windows before the first PUT.
    let tmp = ready.with_extension("tmp");
    std::fs::write(&tmp, serde_json::to_vec(&vec![endpoint]).unwrap()).map_err(|e| e.to_string())?;
    std::fs::rename(&tmp, ready).map_err(|e| e.to_string())?;
    let deadline = Instant::now() + Duration::from_secs(1800);
    while !stop.exists() && Instant::now() < deadline {
        sessions.retain(|s| !s.is_finished());
        match listener.accept() {
            Ok((socket, _)) if sessions.len() < WORKERS => {
                let (service, buffers, copies, counters, stopping) = (
                    Arc::clone(&service), Arc::clone(&buffers), Arc::clone(&copies),
                    Arc::clone(&counters), Arc::clone(&stopping),
                );
                sessions.push(thread::spawn(move || {
                    let mut connection = Connection::finish_handshake(
                        Channel::open_mode(true).unwrap(), socket, Duration::from_secs(5), true, WINDOW,
                    ).unwrap();
                    connection.window_bytes = WINDOW;
                    counters.sessions.fetch_add(1, Ordering::Relaxed);
                    while !stopping.load(Ordering::Acquire) {
                        let _exchange = connection.exchange_context();
                        let layout = match connection.receive_layout(Duration::from_millis(100)) {
                            Ok(Some(layout)) => layout,
                            Ok(None) => continue,
                            Err(_) => break,
                        };
                        let total = layout.logical.iter().skip(1).sum::<usize>();
                        let before = connection.output_windows.len();
                        let packet = if staged { receive_staged(&mut connection, layout, &copies) }
                            else { connection.receive_shared_layout(layout) };
                        let Ok(packet) = packet else { break };
                        counters.windows.fetch_add(connection.output_windows.len()-before, Ordering::Relaxed);
                        if total > 0 {
                            counters.payload.fetch_add(total, Ordering::Relaxed);
                            counters.packets.fetch_add(1, Ordering::Relaxed);
                        }
                        if connection.reply(&service, packet, &buffers).is_err() { break; }
                    }
                }));
            }
            Ok(_) => (),
            Err(e) if e.kind() == ErrorKind::WouldBlock => thread::sleep(Duration::from_millis(2)),
            Err(e) => return Err(e.to_string()),
        }
    }
    stopping.store(true, Ordering::Release);
    for session in sessions { session.join().map_err(|_| "probe server panicked")?; }
    if !stop.exists() { return Err("probe server deadline expired".into()); }
    let value = serde_json::json!({"schema":"tq.put-receive-server.v1", "staged":staged,
        "payload_bytes":counters.payload.load(Ordering::Relaxed),
        "payload_packets":counters.packets.load(Ordering::Relaxed),
        "created_windows":counters.windows.load(Ordering::Relaxed),
        "sessions":counters.sessions.load(Ordering::Relaxed), "window_bytes":WINDOW,
        "maximum_live_window_bytes":WORKERS*2*WINDOW, "copy_workers":32,
        "pool_and_window_initialization_in_first_payload":true});
    std::fs::write(receipt, serde_json::to_vec(&value).unwrap()).map_err(|e| e.to_string())
}

#[test]
#[ignore = "explicit two-node diagnostic server, not a production service"]
fn put_receive_server() {
    let staged = match std::env::var("TQ_PUT_RECEIVE_MODE").unwrap().as_str() {
        "direct" => false, "staged" => true, _ => panic!("invalid receive control"),
    };
    server(staged, Path::new(&std::env::var("TQ_PUT_RECEIVE_READY").unwrap()),
        Path::new(&std::env::var("TQ_PUT_RECEIVE_STOP").unwrap()),
        Path::new(&std::env::var("TQ_PUT_RECEIVE_RECEIPT").unwrap())).unwrap();
}

#[test]
fn staged_receive_preserves_frames_and_owns_values_after_window_reuse() {
    const SIZE: usize = 65536;
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let sender = thread::spawn(move || {
        let (socket, _) = listener.accept().unwrap();
        let connection = Connection::finish_handshake(Channel::open().unwrap(), socket,
            Duration::from_secs(5), true, SIZE).unwrap();
        for n in [0, 1, SIZE*3+17, SIZE*2+11] {
            let payload: Vec<_> = (0..n).map(|i| (i % 251) as u8).collect();
            let mut packet = vec![Frame::Owned(b"header".to_vec())];
            packet.extend(Frame::split_payload(payload, &[n/2, 0, n-n/2]).unwrap());
            connection.send_frames(&packet).unwrap();
        }
    });
    let (channel, socket) = connect_prepared(address, Duration::from_secs(5), Channel::open).unwrap();
    let mut connection = Connection::finish_handshake(channel, socket, Duration::from_secs(5), false, SIZE).unwrap();
    connection.window_bytes = SIZE;
    let copies = CopyExecutor::new(2).unwrap();
    let mut kept = vec![];
    for n in [0, 1, SIZE*3+17, SIZE*2+11] {
        let layout = connection.receive_layout(Duration::from_secs(5)).unwrap().unwrap();
        let packet = receive_staged(&mut connection, layout, &copies).unwrap();
        assert_eq!(packet.len(), 4);
        assert_eq!(packet[0].as_ref(), b"header");
        assert!(packet[2].is_empty());
        kept.push((n, packet));
    }
    assert_eq!(connection.output_windows.len(), 2);
    drop(connection);
    sender.join().unwrap();
    for (n, packet) in kept {
        let payload: Vec<_> = packet.iter().skip(1).flat_map(|f| f.iter().copied()).collect();
        assert_eq!(payload, (0..n).map(|i| (i%251) as u8).collect::<Vec<_>>());
    }
}

#[test]
fn staged_receive_rejects_late_bad_lengths_and_drains_borrowed_windows() {
    const SIZE: usize = 65536;
    for bad_length in [None, Some(SIZE - 1), Some(SIZE + 1)] {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let (done, wait) = mpsc::channel();
        let sender = thread::spawn(move || {
            let (socket, _) = listener.accept().unwrap();
            let connection = Connection::finish_handshake(Channel::open().unwrap(), socket,
                Duration::from_secs(3), true, SIZE).unwrap();
            let mut packet = vec![Frame::Owned(b"header".to_vec())];
            packet.extend(Frame::split_payload(vec![17; SIZE*3], &[SIZE*3]).unwrap());
            let (layout, runs) = packet_wire::plan(&packet, SIZE).unwrap();
            connection.send_bytes(&layout.counts()).unwrap();
            connection.send_bytes(&layout.encoded_lengths()).unwrap();
            connection.send_bytes(&packet[0]).unwrap();
            connection.send_bytes(runs[1].bytes(&packet)).unwrap();
            if let Some(n) = bad_length { let _ = connection.send_bytes(&vec![19; n]); }
            let _ = wait.recv_timeout(Duration::from_secs(3));
        });
        let (channel, socket) = connect_prepared(address, Duration::from_secs(3), Channel::open).unwrap();
        let mut connection = Connection::finish_handshake(channel, socket, Duration::from_secs(3), false, SIZE).unwrap();
        connection.window_bytes = SIZE;
        connection.timeout = Duration::from_millis(300);
        let layout = connection.receive_layout(Duration::from_secs(3)).unwrap().unwrap();
        assert!(receive_staged(&mut connection, layout, &CopyExecutor::new(2).unwrap()).is_err());
        // No payload was returned. CPU leases have joined even after a prior
        // good window, and the failed receive no longer owns either window.
        for window in &mut connection.output_windows { window.bytes_mut().unwrap().fill(91); }
        let weak: Vec<_> = connection.output_windows.iter().map(|w| Arc::downgrade(&w.shared_bytes())).collect();
        let _ = done.send(());
        drop(connection);
        sender.join().unwrap();
        assert!(weak.iter().all(|w| w.upgrade().is_none()));
    }
}
