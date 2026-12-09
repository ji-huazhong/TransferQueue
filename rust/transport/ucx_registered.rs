// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

//! Context-bound host registration and a transport-only diagnostic using the
//! same post/progress/cancel path as ordinary packets.
use super::*;
use std::ops::Range;
use std::time::Instant;

#[derive(Clone, Copy)]
pub(crate) struct ReceiveLayout {
    pub segments: usize,
    pub range_messages: bool,
}

impl Default for ReceiveLayout {
    fn default() -> Self {
        Self {
            segments: 1,
            range_messages: false,
        }
    }
}

enum ChannelOwner<'a> {
    Borrowed(&'a Channel),
    Owned(Arc<Channel>),
}

impl std::ops::Deref for ChannelOwner<'_> {
    type Target = Channel;
    fn deref(&self) -> &Channel {
        match self {
            Self::Borrowed(channel) => channel,
            Self::Owned(channel) => channel,
        }
    }
}

/// A mapped range owns its backing allocation. It never outlives the channel;
/// all callers complete or cancel/drain before releasing this registration.
pub(super) struct RegisteredRegion<'owner> {
    channel: ChannelOwner<'owner>,
    owner: Arc<Vec<u8>>,
    range: std::ops::Range<usize>,
    handle: Option<NonNull<c_void>>,
    map_seconds: f64,
}

impl<'owner> RegisteredRegion<'owner> {
    pub(super) fn new(
        channel: &'owner Channel,
        owner: Arc<Vec<u8>>,
        range: std::ops::Range<usize>,
    ) -> Result<Self> {
        Self::map(ChannelOwner::Borrowed(channel), owner, range)
    }

    /// An owner-local persistent window keeps its native context alive until
    /// unmap, independently of Rust field drop order. It is never shared with
    /// CPU workers; only an immutable byte lease crosses threads.
    pub(super) fn owned(
        channel: Arc<Channel>,
        owner: Arc<Vec<u8>>,
        range: std::ops::Range<usize>,
    ) -> Result<RegisteredRegion<'static>> {
        RegisteredRegion::map(ChannelOwner::Owned(channel), owner, range)
    }

    fn map(
        channel: ChannelOwner<'owner>,
        owner: Arc<Vec<u8>>,
        range: std::ops::Range<usize>,
    ) -> Result<Self> {
        if range.is_empty() || range.end > owner.capacity() {
            return Err("invalid registered allocation range".into());
        }
        let mut handle = std::ptr::null_mut();
        let mapping = trace::Span::new("ucx.region_map", range.len() as u64);
        let started = Instant::now();
        // Mapping does not read bytes, including admitted spare capacity. The
        // Arc pins the allocation; send_buffer separately checks initialization.
        let status = unsafe {
            tq_ucx_region_map(
                channel.as_ptr(),
                owner.as_ptr().add(range.start).cast_mut().cast(),
                range.len(),
                &mut handle,
            )
        };
        let map_seconds = started.elapsed().as_secs_f64();
        mapping.finish(status);
        check(status)?;
        let handle = NonNull::new(handle).ok_or("UCX returned an empty registration")?;
        Ok(Self {
            channel,
            owner,
            range,
            handle: Some(handle),
            map_seconds,
        })
    }

    pub(super) fn send_buffer(&self, range: std::ops::Range<usize>) -> Result<Buffer> {
        let handle = self.handle.ok_or("registered region is closed")?;
        if range.start < self.range.start
            || range.end < range.start
            || range.end > self.range.end
            || range.end > self.owner.len()
        {
            return Err("buffer lies outside registered range".into());
        }
        Ok(Buffer {
            data: unsafe { self.owner.as_ptr().add(range.start).cast_mut().cast() },
            length: range.len(),
            region: handle.as_ptr(),
        })
    }

    pub(super) fn shared_bytes(&self) -> Arc<Vec<u8>> {
        Arc::clone(&self.owner)
    }

    pub(super) fn bytes_mut(&mut self) -> Result<&mut [u8]> {
        Arc::get_mut(&mut self.owner)
            .map(|bytes| bytes.as_mut_slice())
            .ok_or("registered allocation is shared".into())
    }

    pub(super) fn receive_buffers(&mut self, lengths: &[usize]) -> Result<Vec<Buffer>> {
        let handle = self.handle.ok_or("registered region is closed")?;
        let total = lengths
            .iter()
            .try_fold(0usize, |n, size| n.checked_add(*size))
            .ok_or("receive byte overflow")?;
        if self.range != (0..total) || self.owner.len() != total {
            return Err("receive must cover the exclusive registered allocation".into());
        }
        let pointer = self.bytes_mut()?.as_mut_ptr();
        let mut offset = 0;
        Ok(lengths
            .iter()
            .map(|&length| {
                let data = unsafe { pointer.add(offset).cast() };
                offset += length;
                Buffer {
                    data,
                    length,
                    region: handle.as_ptr(),
                }
            })
            .collect())
    }

    fn receive_scattered(&mut self, ranges: &[Vec<Range<usize>>], timeout: Duration) -> Result<()> {
        self.receive_plan(ranges, timeout, false)
    }

    fn receive_range_messages(
        &mut self,
        ranges: &[Vec<Range<usize>>],
        timeout: Duration,
    ) -> Result<()> {
        self.receive_plan(ranges, timeout, true)
    }

    fn receive_plan(
        &mut self,
        ranges: &[Vec<Range<usize>>],
        timeout: Duration,
        range_messages: bool,
    ) -> Result<()> {
        let handle = self.handle.ok_or("registered region is closed")?;
        let mut ordered: Vec<_> = ranges.iter().flatten().filter(|r| !r.is_empty()).collect();
        if ranges.is_empty()
            || ranges.iter().any(Vec::is_empty)
            || ranges.iter().map(Vec::len).sum::<usize>() > protocol::MAX_FRAMES
            || ranges.iter().flatten().any(|r| {
                r.start > r.end
                    || r.start < self.range.start
                    || r.end > self.range.end
                    || r.end > self.owner.len()
            })
        {
            return Err("invalid scatter receive ranges".into());
        }
        ordered.sort_unstable_by_key(|r| (r.start, r.end));
        if ordered.windows(2).any(|p| p[0].end > p[1].start) {
            return Err("scatter receive ranges overlap".into());
        }
        let pointer = self.bytes_mut()?.as_mut_ptr();
        let buffers: Vec<Vec<Buffer>> = ranges
            .iter()
            .map(|frame| {
                frame
                    .iter()
                    .map(|range| Buffer {
                        // Ranges were checked against the exclusively owned allocation.
                        data: unsafe { pointer.add(range.start).cast() },
                        length: range.len(),
                        region: handle.as_ptr(),
                    })
                    .collect()
            })
            .collect();
        if range_messages {
            // Each range is a separate contiguous wire message. Reuse the same
            // checked write ownership and C completion/cancellation drain.
            let buffers: Vec<_> = buffers.into_iter().flatten().collect();
            // The checked ranges are disjoint and their exclusive allocation
            // and registration remain live through the synchronous drain.
            return unsafe { transfer_buffers(&self.channel, &buffers, true, timeout) };
        }
        let frames: Vec<_> = buffers
            .iter()
            .map(|pieces| ScatterFrame {
                pieces: pieces.as_ptr(),
                count: pieces.len(),
            })
            .collect();
        let mut diagnostic = TransferTrace::new(frames.len());
        // The exclusive allocation, mapping and both descriptor levels outlive
        // C's completion/cancellation drain. No byte view is published here.
        let status = unsafe {
            tq_ucx_recv_scatter(
                self.channel.as_ptr(),
                frames.as_ptr(),
                frames.len(),
                timeout.as_secs_f64(),
                diagnostic.frames_ptr(),
                diagnostic.progress_ptr(),
            )
        };
        diagnostic.emit(
            true,
            Some(0),
            buffers.iter().map(|f| f.iter().map(|b| b.length).sum()),
            status,
        );
        check(status)
    }

    pub(super) fn unmap(&mut self) -> Result<f64> {
        let Some(handle) = self.handle.take() else {
            return Ok(0.0);
        };
        let unmap = trace::Span::new("ucx.region_unmap", self.range.len() as u64);
        let started = Instant::now();
        let status = unsafe { tq_ucx_region_unmap(self.channel.as_ptr(), handle.as_ptr()) };
        let seconds = started.elapsed().as_secs_f64();
        unmap.finish(status);
        if status != 0 {
            // Retain a strong allocation reference and (in C) its context.
            // No caller may free memory still registered after unmap failed.
            std::mem::forget(Arc::clone(&self.owner));
            return check(status).map(|()| seconds);
        }
        Ok(seconds)
    }
}

impl Drop for RegisteredRegion<'_> {
    fn drop(&mut self) {
        if let Err(error) = self.unmap() {
            eprintln!("UCX region cleanup failed; allocation retained: {error}");
        }
    }
}

struct RegisteredWindow<'owner> {
    region: RegisteredRegion<'owner>,
    lengths: Vec<usize>,
    allocation_seconds: f64,
    receive_ranges: Vec<Vec<Range<usize>>>,
    range_messages: bool,
}

impl<'owner> RegisteredWindow<'owner> {
    fn new(
        channel: &'owner Channel,
        frame_bytes: usize,
        depth: usize,
        layout: ReceiveLayout,
    ) -> Result<Self> {
        let segments = layout.segments;
        let size = frame_bytes
            .checked_mul(depth)
            .ok_or("window size overflow")?;
        if size == 0
            || segments == 0
            || segments > frame_bytes
            || depth
                .checked_mul(segments)
                .is_none_or(|n| n > protocol::MAX_FRAMES)
            || size > protocol::MAX_BYTES
        {
            return Err(
                "registered window must fit the configured message byte/frame limits".into(),
            );
        }
        let allocation = trace::Span::new("ucx.region_allocate_init", size as u64);
        let started = Instant::now();
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(size).map_err(|e| e.to_string())?;
        bytes.resize(size, 0);
        let allocation_seconds = started.elapsed().as_secs_f64();
        allocation.finish(0);
        let region = RegisteredRegion::new(channel, Arc::new(bytes), 0..size)?;
        let receive_ranges: Vec<Vec<Range<usize>>> = (0..depth)
            .map(|frame| {
                let offset = frame * frame_bytes;
                (0..segments)
                    .rev()
                    .map(|i| {
                        let start =
                            offset + i * (frame_bytes / segments) + i.min(frame_bytes % segments);
                        let length =
                            frame_bytes / segments + usize::from(i < frame_bytes % segments);
                        start..start + length
                    })
                    .collect()
            })
            .collect();
        let lengths = if layout.range_messages {
            receive_ranges.iter().flatten().map(Range::len).collect()
        } else {
            vec![frame_bytes; depth]
        };
        Ok(Self {
            region,
            lengths,
            allocation_seconds,
            receive_ranges,
            range_messages: layout.range_messages,
        })
    }

    fn transfer(&mut self, receiving: bool, timeout: Duration) -> Result<()> {
        if self.region.handle.is_none() {
            return Err("registered window is closed".into());
        }
        if receiving && self.range_messages {
            return self
                .region
                .receive_range_messages(&self.receive_ranges, timeout);
        }
        if receiving && self.receive_ranges[0].len() > 1 {
            return self.region.receive_scattered(&self.receive_ranges, timeout);
        }
        let buffers = self.region.receive_buffers(&self.lengths)?;
        // receive_buffers checked unique ownership and complete coverage. The
        // window retains allocation and registration until the drain returns.
        unsafe { transfer_buffers(&self.region.channel, &buffers, receiving, timeout) }
    }

    fn unmap(&mut self) -> Result<f64> {
        self.region.unmap()
    }

    fn values_match(&self, seed: u8) -> bool {
        let mut logical = 0usize;
        self.receive_ranges.iter().flatten().all(|range| {
            self.region.owner[range.clone()].iter().all(|&byte| {
                let matches = byte == (pattern(logical) ^ seed);
                logical += 1;
                matches
            })
        })
    }
}

/// # Safety
/// Callers must keep validated buffers and registrations alive until this
/// synchronous completion/cancellation drain returns. Receive destinations
/// must be disjoint and exclusively writable; send sources must stay immutable.
pub(super) unsafe fn transfer_buffers(
    channel: &Channel,
    buffers: &[Buffer],
    receiving: bool,
    timeout: Duration,
) -> Result<()> {
    let mut diagnostic = TransferTrace::new(buffers.len());
    let status = unsafe {
        let transfer = if receiving {
            tq_ucx_recvv
        } else {
            tq_ucx_sendv
        };
        transfer(
            channel.as_ptr(),
            buffers.as_ptr(),
            buffers.len(),
            timeout.as_secs_f64(),
            diagnostic.frames_ptr(),
            diagnostic.progress_ptr(),
        )
    };
    diagnostic.emit(receiving, Some(0), buffers.iter().map(|b| b.length), status);
    check(status)
}

// Small RC control records share the same worker, outside or explicitly inside
// the indicated timing boundary. Bootstrap TCP never carries payload.
pub(super) fn control(
    channel: &Channel,
    bytes: &mut [u8],
    receiving: bool,
    timeout: Duration,
) -> Result<()> {
    let mut diagnostic = TransferTrace::new(1);
    let status = unsafe {
        if receiving {
            tq_ucx_recv(
                channel.as_ptr(),
                bytes.as_mut_ptr().cast(),
                bytes.len(),
                timeout.as_secs_f64(),
                diagnostic.frames_ptr(),
                diagnostic.progress_ptr(),
            )
        } else {
            tq_ucx_send(
                channel.as_ptr(),
                bytes.as_ptr().cast(),
                bytes.len(),
                timeout.as_secs_f64(),
                diagnostic.frames_ptr(),
                diagnostic.progress_ptr(),
            )
        }
    };
    diagnostic.emit(receiving, None, [bytes.len()], status);
    check(status)
}

pub(super) fn acknowledgement(channel: &Channel, receiving: bool, timeout: Duration) -> Result<()> {
    let mut bytes = if receiving { [0] } else { [0x71] };
    control(channel, &mut bytes, receiving, timeout)?;
    if bytes != [0x71] {
        return Err("registered probe peer rejected operation".into());
    }
    Ok(())
}

pub(super) fn pattern(index: usize) -> u8 {
    let mixed = (index as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    (mixed ^ (mixed >> 32) ^ (mixed >> 57)) as u8
}

fn execute(
    connection: Connection,
    receiving: bool,
    frame_bytes: usize,
    depth: usize,
    iterations: usize,
    layout: ReceiveLayout,
) -> Result<serde_json::Value> {
    execute_timed(
        connection,
        receiving,
        frame_bytes,
        depth,
        iterations,
        layout,
        None,
    )
}

pub(super) struct ProbeOwner<'a> {
    pub gate: &'a super::super::probe_gate::StartGate,
    pub finished: &'a super::super::probe_gate::StartGate,
    pub epoch: Instant,
    pub id: usize,
    pub count: usize,
}

pub(super) fn execute_timed(
    connection: Connection,
    receiving: bool,
    frame_bytes: usize,
    depth: usize,
    iterations: usize,
    layout: ReceiveLayout,
    owner: Option<ProbeOwner<'_>>,
) -> Result<serde_json::Value> {
    let channel = &connection.channel;
    let timeout = connection.timeout;
    let mut parameters = vec![
        if owner.is_some() { 4 } else { 3 },
        frame_bytes as u64,
        depth as u64,
        iterations as u64,
        layout.segments as u64,
        u64::from(layout.range_messages),
    ];
    if let Some(owner) = &owner {
        parameters.extend([owner.count as u64, owner.id as u64]);
    }
    let expected: Vec<u8> = parameters.into_iter().flat_map(u64::to_le_bytes).collect();
    let mut config = if receiving {
        vec![0; expected.len()]
    } else {
        expected.clone()
    };
    control(channel, &mut config, receiving, timeout)?;
    if config != expected {
        return Err("registered probe configuration mismatch".into());
    }
    let mut window = RegisteredWindow::new(channel, frame_bytes, depth, layout)?;
    let seed = owner.as_ref().map_or(0, |owner| (owner.id + 1) as u8);
    if !receiving {
        for (i, byte) in window.region.bytes_mut()?.iter_mut().enumerate() {
            *byte = pattern(i) ^ seed;
        }
    }
    acknowledgement(channel, !receiving, timeout)?; // receiver finished allocation/map
    let warming = Instant::now();
    window.transfer(receiving, timeout)?; // one separately reported warm-up window
    if receiving {
        if !window.values_match(seed) {
            return Err("registered probe warm-up value mismatch".into());
        }
        window.region.bytes_mut()?.fill(0);
    }
    acknowledgement(channel, !receiving, timeout)?;
    let warmup_seconds = warming.elapsed().as_secs_f64();
    if let Some(owner) = &owner {
        owner.gate.wait(timeout)?;
        // Both local groups must be ready before a sender starts its timer.
        acknowledgement(channel, !receiving, timeout)?;
        owner.gate.check()?;
    }
    let started = Instant::now();
    for _ in 0..iterations {
        if let Some(owner) = &owner {
            owner.gate.check()?;
        }
        window.transfer(receiving, timeout)?;
    }
    // The sender's measured interval ends only after the receiver drained its
    // last window. It includes acknowledgement latency, not final value scan.
    acknowledgement(channel, !receiving, timeout)?;
    let ended = Instant::now();
    let transfer_seconds = ended.duration_since(started).as_secs_f64();
    if let Some(owner) = &owner {
        // Keep a fast owner's full value scan out of slower owners' transfer
        // intervals. Errors abort this gate as well as the readiness gate.
        owner.finished.wait(timeout)?;
    }
    if receiving && !window.values_match(seed) {
        return Err("registered probe final value mismatch".into());
    }
    acknowledgement(channel, !receiving, timeout)?; // validation, outside timing
    let allocation_seconds = window.allocation_seconds;
    let map_seconds = window.region.map_seconds;
    let window_bytes = window.region.owner.len();
    let unmap_seconds = window.unmap()?;
    let payload_bytes = (window_bytes as u64)
        .checked_mul(iterations as u64)
        .ok_or("probe payload byte overflow")?;
    let mut result = serde_json::json!({
        "schema":"tq.registered-transport-probe.v1",
        "role":if receiving { "receiver" } else { "sender" },
        "frame_bytes":frame_bytes, "depth":depth, "iterations":iterations,
        "receive_segments_per_frame":layout.segments,
        "receive_layout":if layout.segments == 1 { "contiguous" } else { "reversed-disjoint-ranges" },
        "range_messages":layout.range_messages,
        "payload_messages_per_window":window.lengths.len(),
        "window_bytes":window_bytes, "payload_bytes":payload_bytes,
        "allocation_init_seconds":allocation_seconds, "map_seconds":map_seconds,
        "transfer_seconds":transfer_seconds, "unmap_seconds":unmap_seconds,
        "payload_gbps":payload_bytes as f64 * 8.0 / transfer_seconds / 1e9,
        "warmup_windows":1, "warmup_seconds":warmup_seconds,
        "warmup_and_final_values_verified":true,
        "scope":"Reusable registered host window; post/progress and remote-drain acknowledgement included. No storage, API preprocessing or output copy; not pure wire time."
    });
    if let Some(owner) = owner {
        result["owner_id"] = owner.id.into();
        result["transfer_start_ns"] =
            (started.duration_since(owner.epoch).as_nanos() as u64).into();
        result["transfer_end_ns"] = (ended.duration_since(owner.epoch).as_nanos() as u64).into();
    }
    Ok(result)
}

pub(crate) fn probe(
    endpoint: &str,
    receiving: bool,
    frame_bytes: usize,
    depth: usize,
    iterations: usize,
    timeout_seconds: f64,
    layout: ReceiveLayout,
) -> Result<serde_json::Value> {
    require_rdma_tls()?;
    validate(frame_bytes, depth, iterations, timeout_seconds, layout)?;
    let timeout = Duration::from_secs_f64(timeout_seconds);
    let connection = if receiving {
        let listener = TcpListener::bind(
            endpoint
                .strip_prefix("ucx://")
                .ok_or("expected ucx://host:port")?,
        )
        .map_err(|e| e.to_string())?;
        listener.set_nonblocking(true).map_err(|e| e.to_string())?;
        let deadline = Instant::now() + timeout;
        let stream = loop {
            match listener.accept() {
                Ok((stream, _)) => break stream,
                Err(error)
                    if error.kind() == ErrorKind::WouldBlock && Instant::now() < deadline =>
                {
                    thread::sleep(Duration::from_millis(2))
                }
                Err(error) => return Err(format!("registered probe accept: {error}")),
            }
        };
        Connection::handshake(stream, timeout, true)?
    } else {
        Connection::connect_with_window(endpoint, timeout, 0)?
    };
    execute(
        connection,
        receiving,
        frame_bytes,
        depth,
        iterations,
        layout,
    )
}

pub(super) fn validate(
    frame_bytes: usize,
    depth: usize,
    iterations: usize,
    timeout_seconds: f64,
    layout: ReceiveLayout,
) -> Result<()> {
    let receive_segments = layout.segments;
    if frame_bytes == 0
        || depth == 0
        || depth > protocol::MAX_FRAMES
        || receive_segments == 0
        || receive_segments > frame_bytes
        || depth
            .checked_mul(receive_segments)
            .is_none_or(|n| n > protocol::MAX_FRAMES)
        || frame_bytes
            .checked_mul(depth)
            .is_none_or(|n| n > protocol::MAX_BYTES)
        || iterations == 0
        || iterations > 1_000_000
        || !timeout_seconds.is_finite()
        || !(0.0..=300.0).contains(&timeout_seconds)
        || timeout_seconds == 0.0
    {
        return Err("invalid registered transport probe parameters".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;

    #[test]
    fn spare_capacity_can_be_mapped_but_never_sent_or_received_as_payload() {
        let channel = Channel::open().unwrap();
        let mut bytes = Vec::with_capacity(4096);
        bytes.extend_from_slice(&[7; 1024]);
        let mut region = RegisteredRegion::new(&channel, Arc::new(bytes), 0..4096).unwrap();
        assert!(region.send_buffer(0..1024).is_ok());
        assert!(region.send_buffer(1024..4096).is_err());
        assert!(region.receive_buffers(&[4096]).is_err());
        assert!(
            region
                .receive_plan(
                    &[vec![0..2048, 2048..4096]],
                    Duration::from_millis(100),
                    false
                )
                .is_err()
        );
        region.unmap().unwrap();
        assert!(region.send_buffer(0..1024).is_err());
        assert_eq!(region.bytes_mut().unwrap(), &[7; 1024]);
    }

    #[test]
    fn region_rejects_mutable_receive_while_storage_has_an_alias() {
        let channel = Channel::open().unwrap();
        let owner = Arc::new(vec![7; 1024]);
        let mut region =
            RegisteredRegion::new(&channel, Arc::clone(&owner), 0..owner.len()).unwrap();
        assert!(region.receive_buffers(&[512, 512]).is_err());
        assert!(region.send_buffer(512..1024).is_ok());
        assert!(region.send_buffer(512..1025).is_err());
        region.unmap().unwrap();
        assert!(region.send_buffer(0..1024).is_err());
        assert!(owner.iter().all(|&byte| byte == 7));
    }

    #[test]
    fn reused_registered_window_transfers_disjoint_slices_and_verifies_values() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = format!("ucx://{}", listener.local_addr().unwrap());
        let server = thread::spawn(move || {
            let (socket, _) = listener.accept().unwrap();
            let connection = Connection::handshake(socket, Duration::from_secs(5), true).unwrap();
            execute(
                connection,
                true,
                1024 * 1024,
                4,
                3,
                ReceiveLayout::default(),
            )
            .unwrap()
        });
        let connection = Connection::connect(&endpoint, Duration::from_secs(5)).unwrap();
        let sent = execute(
            connection,
            false,
            1024 * 1024,
            4,
            3,
            ReceiveLayout::default(),
        )
        .unwrap();
        let received = server.join().unwrap();
        assert_eq!(sent["payload_bytes"], 12 * 1024 * 1024);
        assert_eq!(sent["payload_bytes"], received["payload_bytes"]);
        assert_eq!(received["warmup_and_final_values_verified"], true);
        assert!(sent["map_seconds"].as_f64().unwrap() > 0.0);
        assert!(received["unmap_seconds"].as_f64().unwrap() > 0.0);
    }

    #[test]
    fn cancelled_registered_send_drains_before_unmap_and_rejects_reuse() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = format!("ucx://{}", listener.local_addr().unwrap());
        let (release, waiting) = mpsc::channel();
        let server = thread::spawn(move || {
            let (socket, _) = listener.accept().unwrap();
            let _connection = Connection::handshake(socket, Duration::from_secs(5), true).unwrap();
            let _ = waiting.recv_timeout(Duration::from_secs(5));
        });
        let connection = Connection::connect(&endpoint, Duration::from_secs(5)).unwrap();
        let mut window = RegisteredWindow::new(
            &connection.channel,
            8 * 1024 * 1024,
            4,
            ReceiveLayout::default(),
        )
        .unwrap();
        let started = Instant::now();
        assert!(window.transfer(false, Duration::from_millis(200)).is_err());
        window.unmap().unwrap();
        window.region.bytes_mut().unwrap().fill(91); // no outstanding DMA may still read this memory
        assert!(
            window
                .transfer(false, Duration::from_millis(200))
                .unwrap_err()
                .contains("closed")
        );
        assert!(started.elapsed() < Duration::from_secs(2));
        drop(window);
        drop(connection);
        let _ = release.send(());
        server.join().unwrap();
    }

    #[test]
    fn registered_layouts_receive_uneven_reordered_ranges_with_reused_mapping() {
        for range_messages in [false, true] {
            let layout = ReceiveLayout {
                segments: 7,
                range_messages,
            };
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let endpoint = format!("ucx://{}", listener.local_addr().unwrap());
            let server = thread::spawn(move || {
                let (socket, _) = listener.accept().unwrap();
                let connection =
                    Connection::handshake(socket, Duration::from_secs(5), true).unwrap();
                execute(connection, true, 1024 * 1024 + 7, 4, 3, layout).unwrap()
            });
            let connection = Connection::connect(&endpoint, Duration::from_secs(5)).unwrap();
            let sent = execute(connection, false, 1024 * 1024 + 7, 4, 3, layout).unwrap();
            let received = server.join().unwrap();
            assert_eq!(sent["payload_bytes"], received["payload_bytes"]);
            assert_eq!(received["receive_segments_per_frame"], 7);
            assert_eq!(received["range_messages"], range_messages);
            assert_eq!(
                received["payload_messages_per_window"],
                if range_messages { 28 } else { 4 }
            );
            assert_eq!(received["warmup_and_final_values_verified"], true);
        }
    }

    #[test]
    // Each Vec intentionally contains destination ranges, not their indices.
    #[allow(clippy::single_range_in_vec_init)]
    fn registered_layouts_rejects_overlapping_outside_or_aliased_destinations() {
        for range_messages in [false, true] {
            let channel = Channel::open().unwrap();
            let owner = Arc::new(vec![0; 32]);
            let mut region = RegisteredRegion::new(&channel, Arc::clone(&owner), 0..32).unwrap();
            let timeout = Duration::from_millis(100);
            assert!(
                region
                    .receive_plan(&[vec![0..16], vec![8..24]], timeout, range_messages)
                    .unwrap_err()
                    .contains("overlap")
            );
            assert!(
                region
                    .receive_plan(&[vec![0..33]], timeout, range_messages)
                    .is_err()
            );
            assert!(
                region
                    .receive_plan(&[vec![]], timeout, range_messages)
                    .is_err()
            );
            assert!(
                region
                    .receive_plan(&[vec![0..16]], timeout, range_messages)
                    .unwrap_err()
                    .contains("shared")
            );
            assert!(owner.iter().all(|&byte| byte == 0));
        }
    }

    #[test]
    // An empty frame has one empty destination range, not zero descriptors.
    #[allow(clippy::single_range_in_vec_init)]
    fn registered_layouts_preserves_gaps_and_accepts_empty_frames_and_pieces() {
        for range_messages in [false, true] {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let endpoint = format!("ucx://{}", listener.local_addr().unwrap());
            let server = thread::spawn(move || {
                let (socket, _) = listener.accept().unwrap();
                let connection =
                    Connection::handshake(socket, Duration::from_secs(5), true).unwrap();
                connection.send_bytes(&[]).unwrap();
                if range_messages {
                    connection.send_bytes(b"01234567").unwrap();
                    connection.send_bytes(b"").unwrap();
                    connection.send_bytes(b"89abcdef").unwrap();
                } else {
                    connection.send_bytes(b"0123456789abcdef").unwrap();
                }
            });
            let connection = Connection::connect(&endpoint, Duration::from_secs(5)).unwrap();
            let mut region =
                RegisteredRegion::new(&connection.channel, Arc::new(vec![0xcc; 64]), 0..64)
                    .unwrap();
            region
                .receive_plan(
                    &[vec![64..64], vec![32..40, 40..40, 0..8]],
                    Duration::from_secs(5),
                    range_messages,
                )
                .unwrap();
            region.unmap().unwrap();
            assert_eq!(&region.owner[32..40], b"01234567");
            assert_eq!(&region.owner[0..8], b"89abcdef");
            assert!(
                region.owner[8..32]
                    .iter()
                    .chain(&region.owner[40..])
                    .all(|&byte| byte == 0xcc)
            );
            server.join().unwrap();
        }
    }

    #[test]
    fn registered_layouts_short_or_missing_frame_drains_before_unmap_and_reuse() {
        for range_messages in [false, true] {
            for short in [false, true] {
                let listener = TcpListener::bind("127.0.0.1:0").unwrap();
                let endpoint = format!("ucx://{}", listener.local_addr().unwrap());
                let (release, waiting) = mpsc::channel();
                let server = thread::spawn(move || {
                    let (socket, _) = listener.accept().unwrap();
                    let connection =
                        Connection::handshake(socket, Duration::from_secs(3), true).unwrap();
                    if short {
                        connection.send_bytes(b"x").unwrap();
                    }
                    let _ = waiting.recv_timeout(Duration::from_secs(3));
                });
                let connection = Connection::connect(&endpoint, Duration::from_secs(3)).unwrap();
                let mut region =
                    RegisteredRegion::new(&connection.channel, Arc::new(vec![0; 16]), 0..16)
                        .unwrap();
                let started = Instant::now();
                let result = region.receive_plan(
                    &[vec![8..10, 0..2], vec![12..14, 4..6]],
                    Duration::from_millis(200),
                    range_messages,
                );
                region.unmap().unwrap();
                region.bytes_mut().unwrap().fill(91);
                let _ = release.send(());
                server.join().unwrap();
                assert!(result.is_err());
                assert!(started.elapsed() < Duration::from_secs(2));
                assert!(region.owner.iter().all(|&byte| byte == 91));
            }
        }
    }
}
