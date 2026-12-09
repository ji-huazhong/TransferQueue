// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

use crate::{
    Result,
    buffers::{BufferPool, Frame},
    protocol::{self, Packet},
    server::Service,
    trace,
};
use std::{
    ffi::{CStr, c_char, c_int, c_void},
    io::ErrorKind,
    net::{Shutdown, SocketAddr, TcpListener, TcpStream, ToSocketAddrs},
    ptr::NonNull,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread::{self, JoinHandle},
    time::Duration,
};

#[path = "ucx_diagnostics.rs"]
mod diagnostics;
use super::ucx_packet::{self as packet_wire, Layout};
use diagnostics::{CallTrace, FrameTrace, ProgressTrace, TransferTrace};
#[path = "ucx_context.rs"]
mod context;
pub(super) use context::SharedContext;
#[path = "ucx_control.rs"]
mod control_receive;
#[path = "ucx_output.rs"]
mod output;
#[path = "ucx_peer_group.rs"]
mod peer_group;
#[path = "ucx_receive.rs"]
mod receive;
#[path = "ucx_registered.rs"]
pub(super) mod registered;
#[path = "ucx_registered_group.rs"]
pub(super) mod registered_group;
#[path = "ucx_rma.rs"]
mod rma;
pub(super) use peer_group::PeerGroup;

#[path = "ucx_stream.rs"]
pub(super) mod stream;

#[repr(C)]
struct Buffer {
    data: *mut c_void,
    length: usize,
    region: *mut c_void,
}

#[repr(C)]
struct ScatterFrame {
    pieces: *const Buffer,
    count: usize,
}

unsafe extern "C" {
    fn tq_ucx_probe_set_active_poll(channel: *mut c_void, enabled: c_int);
    fn tq_ucx_explicit_registration_supported() -> c_int;
    fn tq_ucx_region_map(
        channel: *mut c_void,
        data: *mut c_void,
        length: usize,
        region: *mut *mut c_void,
    ) -> c_int;
    fn tq_ucx_region_unmap(channel: *mut c_void, region: *mut c_void) -> c_int;
    fn tq_ucx_open_rma(error: *mut *const c_char, tracing: c_int) -> *mut c_void;
    fn tq_ucx_open_peer(channel: *mut c_void, error: *mut *const c_char) -> *mut c_void;
    fn tq_ucx_fail(channel: *mut c_void);
    fn tq_ucx_open(error: *mut *const c_char, tracing: c_int) -> *mut c_void;
    fn tq_ucx_receive_tag(channel: *mut c_void) -> u64;
    fn tq_ucx_set_send_tag(channel: *mut c_void, tag: u64) -> c_int;
    fn tq_ucx_address(
        channel: *mut c_void,
        address: *mut *mut c_void,
        length: *mut usize,
        trace: *mut CallTrace,
    ) -> c_int;
    fn tq_ucx_release_address(channel: *mut c_void, address: *mut c_void);
    fn tq_ucx_connect(channel: *mut c_void, address: *const c_void, trace: *mut CallTrace)
    -> c_int;
    fn tq_ucx_flush(channel: *mut c_void, timeout: f64) -> c_int;
    fn tq_ucx_send(
        channel: *mut c_void,
        data: *const c_void,
        length: usize,
        timeout: f64,
        frame: *mut FrameTrace,
        progress: *mut ProgressTrace,
    ) -> c_int;
    fn tq_ucx_recv(
        channel: *mut c_void,
        data: *mut c_void,
        length: usize,
        timeout: f64,
        frame: *mut FrameTrace,
        progress: *mut ProgressTrace,
    ) -> c_int;
    fn tq_ucx_sendv(
        channel: *mut c_void,
        buffers: *const Buffer,
        count: usize,
        timeout: f64,
        frames: *mut FrameTrace,
        progress: *mut ProgressTrace,
    ) -> c_int;
    fn tq_ucx_recvv(
        channel: *mut c_void,
        buffers: *const Buffer,
        count: usize,
        timeout: f64,
        frames: *mut FrameTrace,
        progress: *mut ProgressTrace,
    ) -> c_int;
    fn tq_ucx_recv_scatter(
        channel: *mut c_void,
        frames: *const ScatterFrame,
        count: usize,
        timeout: f64,
        traces: *mut FrameTrace,
        progress: *mut ProgressTrace,
    ) -> c_int;
    fn tq_ucx_timeout(status: c_int) -> c_int;
    fn tq_ucx_error(status: c_int) -> *const c_char;
    fn tq_ucx_close(channel: *mut c_void);
}

pub struct Connection {
    channel: Arc<Channel>,
    output_windows: Vec<registered::RegisteredRegion<'static>>,
    payload_cache: Option<Arc<BufferPool>>,
    payload_window: Option<Box<receive::CachedWindow>>,
    window_bytes: usize,
    timeout: Duration,
    control: TcpStream,
    trace_id: u64,
    exchange: u64,
    send_target: usize,
    receive_target: usize,
    rma_budget: Option<rma::Budget>,
    rma_targets: Option<std::rc::Rc<rma::Targets>>,
    read_snapshots: Option<crate::read_snapshot::Session>,
}
// A connection has exclusive Rust ownership. C serializes worker API calls;
// shared-worker callbacks publish only atomic completion/error.
unsafe impl Send for Connection {}

// Own native resources before TCP exists, including the failed-connect path.
struct Channel(NonNull<c_void>, bool);

impl Channel {
    fn open() -> Result<Self> {
        Self::open_mode(false)
    }

    fn open_mode(rma: bool) -> Result<Self> {
        let _span = trace::Span::new("ucx.context_worker_open", 0);
        let mut error = std::ptr::null();
        // The C shim cleans partial failures and returns a static error string.
        let channel = NonNull::new(unsafe {
            if rma {
                tq_ucx_open_rma(&mut error, i32::from(trace::available()))
            } else {
                tq_ucx_open(&mut error, i32::from(trace::available()))
            }
        })
        .ok_or_else(|| unsafe { CStr::from_ptr(error).to_string_lossy().into_owned() })?;
        Ok(Self(channel, rma))
    }

    fn as_ptr(&self) -> *mut c_void {
        self.0.as_ptr()
    }

    fn flush(&self, timeout: Duration) -> Result<()> {
        let span = trace::Span::new("ucx.prepare_endpoint", 0);
        let result = check(unsafe { tq_ucx_flush(self.as_ptr(), timeout.as_secs_f64()) });
        span.finish(i32::from(result.is_err()));
        result
    }
}

impl Drop for Channel {
    fn drop(&mut self) {
        unsafe { tq_ucx_close(self.as_ptr()) };
    }
}

fn connect_prepared<T>(
    address: SocketAddr,
    timeout: Duration,
    prepare: impl FnOnce() -> Result<T>,
) -> Result<(T, TcpStream)> {
    // A peer must not start its socket deadline while we are still preparing
    // the local worker. If connect fails, the prepared owner drops here.
    let prepared = prepare()?;
    let stream = TcpStream::connect_timeout(&address, timeout)
        .map_err(|e| format!("UCX TCP connect: {e}"))?;
    Ok((prepared, stream))
}

fn check(status: c_int) -> Result<()> {
    if status == 0 {
        Ok(())
    } else {
        // UCX returns a static, NUL-terminated status string.
        Err(unsafe { CStr::from_ptr(tq_ucx_error(status)) }
            .to_string_lossy()
            .into_owned())
    }
}

fn require_rdma_tls() -> Result<()> {
    if std::env::var_os("UCX_TLS").is_some_and(|tls| tls != "rc,self") {
        return Err("UCX requires UCX_TLS=rc,self; use the ZMQ backend for TCP".into());
    }
    Ok(())
}

fn contiguous_ranges(mut ranges: Vec<std::ops::Range<usize>>) -> Vec<std::ops::Range<usize>> {
    ranges.sort_unstable_by_key(|range| (range.start, range.end));
    let mut merged: Vec<std::ops::Range<usize>> = vec![];
    for range in ranges {
        if range.is_empty() {
            continue;
        }
        if let Some(last) = merged.last_mut()
            && range.start <= last.end
        {
            last.end = last.end.max(range.end);
            continue;
        }
        merged.push(range);
    }
    merged
}

impl Connection {
    #[cfg(test)]
    pub fn connect(endpoint: &str, timeout: Duration) -> Result<Self> {
        Self::connect_with_window(endpoint, timeout, 0)
    }

    pub fn connect_with_window(
        endpoint: &str,
        timeout: Duration,
        window_bytes: usize,
    ) -> Result<Self> {
        Self::connect_mode(endpoint, timeout, window_bytes, false)
    }

    pub fn connect_mode(
        endpoint: &str,
        timeout: Duration,
        window_bytes: usize,
        rma: bool,
    ) -> Result<Self> {
        require_rdma_tls()?;
        let address = endpoint
            .strip_prefix("ucx://")
            .ok_or("expected ucx://host:port")?
            .to_socket_addrs()
            .map_err(|e| e.to_string())?
            .next()
            .ok_or("empty UCX address")?;
        let target =
            packet_wire::configured_target(std::env::var("TQ_UCX_COALESCE_BYTES").ok().as_deref())?;
        let (channel, stream) = connect_prepared(address, timeout, || Channel::open_mode(rma))?;
        let target = if window_bytes > 0 {
            target.min(window_bytes)
        } else {
            target
        };
        let mut connection = Self::finish_handshake(channel, stream, timeout, false, target)?;
        connection.window_bytes = connection.receive_target.min(window_bytes);
        if rma {
            connection.rma_budget = Some(rma::Budget::new(window_bytes)?);
        }
        Ok(connection)
    }
    fn handshake(stream: TcpStream, timeout: Duration, server: bool) -> Result<Self> {
        Self::handshake_mode(stream, timeout, server, false)
    }
    fn handshake_mode(
        stream: TcpStream,
        timeout: Duration,
        server: bool,
        rma: bool,
    ) -> Result<Self> {
        let target =
            packet_wire::configured_target(std::env::var("TQ_UCX_COALESCE_BYTES").ok().as_deref())?;
        Self::finish_handshake(Channel::open_mode(rma)?, stream, timeout, server, target)
    }

    fn handshake_shared(
        stream: TcpStream,
        timeout: Duration,
        context: &SharedContext,
    ) -> Result<Self> {
        let target =
            packet_wire::configured_target(std::env::var("TQ_UCX_COALESCE_BYTES").ok().as_deref())?;
        Self::finish_handshake(context.open_channel()?, stream, timeout, true, target)
    }
    #[allow(clippy::arc_with_non_send_sync)] // One RPC owner; windows share lifetime, not concurrent UCP access.
    fn finish_handshake(
        channel: Channel,
        stream: TcpStream,
        timeout: Duration,
        server: bool,
        target: usize,
    ) -> Result<Self> {
        let _span = trace::Span::new("ucx.handshake", 0);
        stream
            .set_read_timeout(Some(timeout))
            .map_err(|e| e.to_string())?;
        stream
            .set_write_timeout(Some(timeout))
            .map_err(|e| e.to_string())?;
        // Both peers can carry slab views through their internal data path.
        // A zero target keeps the existing client receive allocation policy.
        let receive_target = if unsafe { tq_ucx_explicit_registration_supported() } != 0 {
            target
        } else {
            0
        };
        let direct_rma = channel.1;
        let mut connection = Self {
            channel: Arc::new(channel),
            output_windows: vec![],
            payload_cache: None,
            payload_window: None,
            window_bytes: 0,
            timeout,
            control: stream,
            trace_id: trace::id(),
            exchange: 0,
            send_target: 0,
            receive_target,
            rma_budget: None,
            rma_targets: None,
            read_snapshots: None,
        };
        let mut address = std::ptr::null_mut();
        let mut length = 0;
        let mut call = CallTrace::default();
        let status = unsafe {
            tq_ucx_address(
                connection.channel.as_ptr(),
                &mut address,
                &mut length,
                call.as_ptr(),
            )
        };
        call.emit("ucx.address_lock_wait", "ucx.address_call", status);
        check(status)?;
        let local = unsafe { std::slice::from_raw_parts(address.cast::<u8>(), length) }.to_vec();
        unsafe {
            tq_ucx_release_address(connection.channel.as_ptr(), address);
        }
        let exchange = trace::Span::new("ucx.address_exchange", local.len() as u64);
        let receive_tag = unsafe { tq_ucx_receive_tag(connection.channel.as_ptr()) };
        let peer = if server {
            let peer = packet_wire::read_hello(&mut connection.control)?;
            packet_wire::write_hello(
                &mut connection.control,
                &local,
                receive_target,
                direct_rma,
                receive_tag,
            )?;
            peer
        } else {
            packet_wire::write_hello(
                &mut connection.control,
                &local,
                receive_target,
                direct_rma,
                receive_tag,
            )?;
            packet_wire::read_hello(&mut connection.control)?
        };
        if peer.direct_rma != direct_rma {
            return Err("UCX RMA capability mismatch; configure both peers consistently".into());
        }
        connection.send_target = target.min(peer.receive_target);
        check(unsafe { tq_ucx_set_send_tag(connection.channel.as_ptr(), peer.receive_tag) })?;
        exchange.finish(0);
        connection
            .control
            .set_nonblocking(true)
            .map_err(|e| e.to_string())?;
        // The worker address is owned until ep_create returns; UCP copies its contents.
        let endpoint = trace::Span::new("ucx.endpoint_connect", 0);
        let mut call = CallTrace::default();
        let status = unsafe {
            tq_ucx_connect(
                connection.channel.as_ptr(),
                peer.address.as_ptr().cast(),
                call.as_ptr(),
            )
        };
        call.emit("ucx.endpoint_lock_wait", "ucx.endpoint_call", status);
        endpoint.finish(status);
        check(status)?;
        Ok(connection)
    }
    fn exchange_context(&mut self) -> trace::Guard {
        self.exchange += 1;
        let mut context = trace::namespaced_context();
        context.0[6] = self.trace_id;
        context.0[7] = self.exchange;
        trace::enter(context)
    }
    fn send_bytes(&self, bytes: &[u8]) -> Result<()> {
        let mut diagnostic = TransferTrace::new(1);
        // C waits for completion/cancellation before returning; the slice stays alive.
        let status = unsafe {
            tq_ucx_send(
                self.channel.as_ptr(),
                bytes.as_ptr().cast(),
                bytes.len(),
                self.timeout.as_secs_f64(),
                diagnostic.frames_ptr(),
                diagnostic.progress_ptr(),
            )
        };
        diagnostic.emit(false, None, [bytes.len()], status);
        check(status)
    }
    fn receive_bytes(&mut self, bytes: &mut [u8], timeout: Duration) -> c_int {
        let mut diagnostic = TransferTrace::new(1);
        let status = unsafe {
            tq_ucx_recv(
                self.channel.as_ptr(),
                bytes.as_mut_ptr().cast(),
                bytes.len(),
                timeout.as_secs_f64(),
                diagnostic.frames_ptr(),
                diagnostic.progress_ptr(),
            )
        };
        diagnostic.emit(true, None, [bytes.len()], status);
        status
    }
    fn send<T: AsRef<[u8]>>(&self, packet: &[T]) -> Result<()> {
        let buffers: Vec<_> = packet
            .iter()
            .map(|frame| Buffer {
                data: frame.as_ref().as_ptr().cast_mut().cast(),
                length: frame.as_ref().len(),
                region: std::ptr::null_mut(),
            })
            .collect();
        let lengths = buffers
            .iter()
            .map(|buffer| buffer.length)
            .collect::<Vec<_>>();
        let layout = Layout::new(lengths.clone(), lengths)?;
        self.send_buffers(&layout, &buffers)
    }

    fn send_buffers(&self, layout: &Layout, buffers: &[Buffer]) -> Result<()> {
        let _span = trace::Span::new(
            "ucx.packet_send",
            layout.logical.iter().map(|&length| length as u64).sum(),
        );
        if buffers.len() != layout.wire.len()
            || buffers
                .iter()
                .zip(&layout.wire)
                .any(|(buffer, &length)| buffer.length != length)
        {
            return Err("UCX message buffers do not match wire layout".into());
        }
        self.send_bytes(&layout.counts())?;
        self.send_bytes(&layout.encoded_lengths())?;
        // The send routine only reads these buffers and drains every operation
        // before returning; packet ownership covers success and cancellation.
        let mut diagnostic = TransferTrace::new(buffers.len());
        let status = unsafe {
            tq_ucx_sendv(
                self.channel.as_ptr(),
                buffers.as_ptr(),
                buffers.len(),
                self.timeout.as_secs_f64(),
                diagnostic.frames_ptr(),
                diagnostic.progress_ptr(),
            )
        };
        diagnostic.emit(false, Some(1), buffers.iter().map(|b| b.length), status);
        check(status)
    }

    fn send_frames(&self, packet: &[Frame]) -> Result<()> {
        if unsafe { tq_ucx_explicit_registration_supported() } == 0 {
            return self.send(packet);
        }
        let started = trace::enabled().then(trace::now);
        let (layout, runs) = packet_wire::plan(packet, self.send_target)?;
        if let Some(started) = started {
            trace::record(
                "ucx.message_plan",
                started,
                trace::now().saturating_sub(started),
                layout.logical.iter().skip(1).map(|&n| n as u64).sum(),
                0,
                [
                    (layout.logical.len() - 1) as u64,
                    (layout.wire.len() - 1) as u64,
                    self.send_target as u64,
                    0,
                ],
            );
        }
        // Map adjacent views once. Only an admitted snapshot's final view may
        // include spare capacity; shards never duplicate that padding or gaps.
        let mut spans = std::collections::BTreeMap::new();
        for frame in packet.iter().skip(1) {
            if let Frame::Shared {
                owner,
                range,
                registration_end,
            } = frame
            {
                if range.is_empty() {
                    continue;
                }
                let entry = spans
                    .entry(Arc::as_ptr(owner) as usize)
                    .or_insert_with(|| (Arc::clone(owner), vec![]));
                entry
                    .1
                    .push(range.start..registration_end.unwrap_or(range.end));
            }
        }
        let mut mapped_bytes = 0usize;
        let mut regions = std::collections::BTreeMap::new();
        for (identity, (owner, ranges)) in spans {
            let mut mapped = vec![];
            for range in contiguous_ranges(ranges) {
                if range.len() > protocol::MAX_BYTES - mapped_bytes {
                    return Err("registered packet exceeds byte limit".into());
                }
                mapped_bytes += range.len();
                let region = registered::RegisteredRegion::new(
                    &self.channel,
                    Arc::clone(&owner),
                    range.clone(),
                )?;
                mapped.push((range, region));
            }
            regions.insert(identity, mapped);
        }
        let buffers = runs
            .iter()
            .map(|run| {
                if run.source > 0
                    && let Frame::Shared { owner, .. } = &packet[run.source]
                    && !run.range.is_empty()
                    && let Some(mapped) = regions.get(&(Arc::as_ptr(owner) as usize))
                {
                    let (_, region) = mapped
                        .iter()
                        .find(|(span, _)| {
                            span.start <= run.range.start && run.range.end <= span.end
                        })
                        .ok_or("packet view has no registered range")?;
                    return region.send_buffer(run.range.clone());
                }
                let bytes = run.bytes(packet);
                Ok(Buffer {
                    data: bytes.as_ptr().cast_mut().cast(),
                    length: bytes.len(),
                    region: std::ptr::null_mut(),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let sent = self.send_buffers(&layout, &buffers);
        // Drain precedes every unmap, including timeout and partial posting.
        // A cleanup failure is fatal to this connection, not hidden by Drop.
        let cleanup = regions
            .values_mut()
            .flatten()
            .try_for_each(|(_, region)| region.unmap().map(|_| ()));
        sent.and(cleanup)
    }

    fn receive_layout(&mut self, idle_timeout: Duration) -> Result<Option<Layout>> {
        let mut count = [0; 16];
        let status = self.receive_bytes(&mut count, idle_timeout);
        if unsafe { tq_ucx_timeout(status) } != 0 {
            // An idle RC endpoint need not detect a departed peer promptly.
            // Retain bootstrap TCP for EOF notification, never for payload.
            return match self.control.peek(&mut [0]) {
                Ok(0) => Err("UCX peer disconnected".into()),
                Ok(_) => Err("unexpected UCX control data".into()),
                Err(error) if error.kind() == ErrorKind::WouldBlock => Ok(None),
                Err(error) => Err(error.to_string()),
            };
        }
        check(status)?;
        let mut sizes = vec![0u8; Layout::descriptor_size(count)?];
        let status = self.receive_bytes(&mut sizes, self.timeout);
        check(status)?;
        let layout = Layout::decode(count, &sizes)?;
        if layout.logical != layout.wire
            && (self.receive_target == 0
                || layout.wire.iter().skip(1).any(|&n| n > self.receive_target))
        {
            return Err("UCX peer exceeded negotiated coalesced receive capability".into());
        }
        Ok(Some(layout))
    }

    fn receive(&mut self, idle_timeout: Duration) -> Result<Option<Packet>> {
        let _span = trace::Span::new("ucx.packet_receive", 0);
        let Some(layout) = self.receive_layout(idle_timeout)? else {
            return Ok(None);
        };
        if layout.logical != layout.wire {
            return Err("coalesced UCX payload requires a shared receive slab".into());
        }
        self.receive_owned(layout.logical).map(Some)
    }

    fn receive_owned(&self, lengths: Vec<usize>) -> Result<Packet> {
        let total = lengths.iter().sum::<usize>() as u64;
        let allocation = trace::Span::new("ucx.receive_alloc_init", total);
        let mut packet: Packet = lengths.into_iter().map(|length| vec![0; length]).collect();
        allocation.finish(0);
        let buffers: Vec<_> = packet
            .iter_mut()
            .map(|frame| Buffer {
                data: frame.as_mut_ptr().cast(),
                length: frame.len(),
                region: std::ptr::null_mut(),
            })
            .collect();
        // All lengths are validated before allocation. The disjoint Vec buffers
        // remain exclusively owned here until every receive has completed.
        let mut diagnostic = TransferTrace::new(buffers.len());
        let status = unsafe {
            tq_ucx_recvv(
                self.channel.as_ptr(),
                buffers.as_ptr(),
                buffers.len(),
                self.timeout.as_secs_f64(),
                diagnostic.frames_ptr(),
                diagnostic.progress_ptr(),
            )
        };
        diagnostic.emit(true, Some(1), buffers.iter().map(|b| b.length), status);
        check(status)?;
        Ok(packet)
    }

    fn receive_shared(&mut self, idle_timeout: Duration) -> Result<Option<Vec<Frame>>> {
        let _span = trace::Span::new("ucx.packet_receive", 0);
        let Some(layout) = self.receive_layout(idle_timeout)? else {
            return Ok(None);
        };
        self.receive_shared_layout(layout).map(Some)
    }

    fn receive_shared_layout(&mut self, layout: Layout) -> Result<Vec<Frame>> {
        // Metadata-only requests do not need registration or a shared slab.
        if unsafe { tq_ucx_explicit_registration_supported() } == 0 {
            return self
                .receive_owned(layout.logical)
                .map(|packet| packet.into_iter().map(Frame::from).collect());
        }
        let total = layout.logical.iter().skip(1).sum::<usize>();
        if total == 0 {
            let mut received = self.receive_owned(layout.wire)?.into_iter();
            let mut packet = vec![Frame::Owned(received.next().unwrap())];
            packet.extend(layout.logical.iter().skip(1).map(|_| Frame::Owned(vec![])));
            return Ok(packet);
        }
        let required = layout.wire.iter().skip(1).copied().max().unwrap_or(0);
        self.prepare_payload_window(required, 2)?;
        let (header, owner) = if let Some(window) = &mut self.payload_window {
            window.receive(&self.channel, &layout.wire, self.timeout)?
        } else {
            receive::receive_payload(&self.channel, &layout.wire, self.timeout)?
        };
        let mut offset = 0;
        let mut packet = vec![Frame::Owned(header)];
        packet.extend(layout.logical.into_iter().skip(1).map(|length| {
            let range = offset..offset + length;
            offset += length;
            if length == 0 {
                Frame::Owned(vec![])
            } else {
                Frame::shared(Arc::clone(&owner), range)
            }
        }));
        Ok(packet)
    }

    fn prepare_payload_window(&mut self, required: usize, maximum_slots: usize) -> Result<()> {
        if required == 0 {
            return Ok(());
        }
        if let Some(pool) = &self.payload_cache {
            if self
                .payload_window
                .as_mut()
                .is_some_and(|w| !w.reshape(required, maximum_slots))
            {
                self.payload_window = None;
            }
            if self.payload_window.is_none() {
                self.payload_window =
                    receive::CachedWindow::new(&self.channel, pool, required, maximum_slots)?
                        .map(Box::new);
            }
        }
        Ok(())
    }
    pub fn call(
        &mut self,
        packet: impl IntoIterator<Item = impl Into<Frame>>,
        buffers: Option<&BufferPool>,
    ) -> Result<Vec<Frame>> {
        let packet: Vec<Frame> = packet.into_iter().map(Into::into).collect();
        let _context = self.exchange_context();
        self.send_request(packet, buffers)?;
        if self.receive_target > 0 {
            self.receive_shared(self.timeout)?
                .ok_or("UCX response timeout".into())
        } else {
            self.receive(self.timeout)?
                .map(|frames| frames.into_iter().map(Frame::Owned).collect())
                .ok_or("UCX response timeout".into())
        }
    }
    fn send_request(&self, packet: Vec<Frame>, buffers: Option<&BufferPool>) -> Result<()> {
        // send_frames drains and unmaps before payload ownership is released.
        // A failed unmap retains an Arc, preventing unsafe pool reclamation.
        let sent = self.send_frames(&packet);
        match buffers {
            Some(buffers) => {
                for frame in packet.into_iter().skip(1) {
                    frame.recycle(buffers);
                }
            }
            None => drop(packet),
        }
        sent
    }
}
impl Drop for Connection {
    fn drop(&mut self) {
        let _ = self.control.shutdown(Shutdown::Both);
    }
}

pub fn serve(
    endpoint: &str,
    workers: usize,
    service: Arc<Service>,
    stopping: Arc<AtomicBool>,
    cache_bytes: usize,
) -> Result<(String, JoinHandle<Result<()>>)> {
    require_rdma_tls()?;
    if !rma::supported() {
        return Err("direct RMA requires UCX >= 1.23".into());
    }
    let listener = TcpListener::bind(
        endpoint
            .strip_prefix("ucx://")
            .ok_or("expected ucx://host:port")?,
    )
    .map_err(|e| e.to_string())?;
    let endpoint = format!(
        "ucx://{}",
        listener.local_addr().map_err(|e| e.to_string())?
    );
    listener.set_nonblocking(true).map_err(|e| e.to_string())?;
    let buffers = Arc::new(BufferPool::new("storage.buffer_pool", cache_bytes));
    let thread = thread::spawn(move || {
        let context = Arc::new(SharedContext::default());
        let mut sessions: Vec<JoinHandle<()>> = vec![];
        while !stopping.load(Ordering::Acquire) {
            #[cfg(test)]
            service.expire_column_groups();
            sessions.retain(|thread| !thread.is_finished());
            match listener.accept() {
                Ok((stream, _)) if sessions.len() < workers => {
                    let service = service.clone();
                    let stopping = stopping.clone();
                    let buffers = buffers.clone();
                    let context = Arc::clone(&context);
                    sessions.push(thread::spawn(move || {
                        let mut connection = match Connection::handshake_shared(
                            stream,
                            Duration::from_secs(5),
                            &context,
                        ) {
                            Ok(connection) => connection,
                            Err(error) => {
                                eprintln!("UCX server handshake failed: {error}");
                                return;
                            }
                        };
                        connection.payload_cache = Some(Arc::clone(&buffers));
                        while !stopping.load(Ordering::Acquire) {
                            let _exchange = connection.exchange_context();
                            match connection.receive_shared(Duration::from_millis(100)) {
                                Ok(Some(packet)) => {
                                    let _context = packet
                                        .first()
                                        .and_then(|h| trace::packet_context(h))
                                        .map(trace::enter);
                                    if trace::enabled() {
                                        trace::record(
                                            "ucx.rpc_link",
                                            trace::now(),
                                            0,
                                            0,
                                            0,
                                            [0; 4],
                                        );
                                    }
                                    if let Err(error) = connection.reply(&service, packet, &buffers)
                                    {
                                        eprintln!("UCX server reply failed: {error}");
                                        break;
                                    }
                                }
                                Ok(None) => continue,
                                Err(_) => break,
                            }
                        }
                        let _ = trace::flush();
                    }));
                }
                Ok(_) => (), // Reject excess connections instead of accumulating waiting threads.
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(2))
                }
                Err(e) => {
                    stopping.store(true, Ordering::Release);
                    for session in sessions {
                        let _ = session.join();
                    }
                    return Err(e.to_string());
                }
            }
        }
        for session in sessions {
            session
                .join()
                .map_err(|_| "UCX session panicked".to_string())?;
        }
        Ok(())
    });
    Ok((endpoint, thread))
}

#[cfg(test)]
mod bootstrap_tests {
    use super::*;
    use std::io::{Read, Write};

    #[test]
    fn registration_coalesces_adjacent_views_without_covering_gaps() {
        assert_eq!(
            contiguous_ranges(vec![12..15, 4..8, 2..4, 3..6, 19..19, 12..15]),
            vec![2..8, 12..15]
        );
        assert!(contiguous_ranges(vec![]).is_empty());
    }

    #[test]
    fn local_preparation_precedes_peer_socket_admission() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let (_, mut stream) = connect_prepared(
            listener.local_addr().unwrap(),
            Duration::from_secs(1),
            || {
                // Deterministic check: connect-before-prepare queues a socket
                // here, even if no server thread has been scheduled yet.
                assert_eq!(listener.accept().unwrap_err().kind(), ErrorKind::WouldBlock);
                Ok(())
            },
        )
        .unwrap();
        let (mut peer, _) = listener.accept().unwrap();
        stream.write_all(b"ready").unwrap();
        let mut bytes = [0; 5];
        peer.read_exact(&mut bytes).unwrap();
        assert_eq!(&bytes, b"ready");
    }

    #[test]
    fn preparation_failure_never_opens_a_peer_socket() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let result = connect_prepared::<()>(
            listener.local_addr().unwrap(),
            Duration::from_secs(1),
            || Err("preparation failed".into()),
        );
        assert_eq!(result.unwrap_err(), "preparation failed");
        assert_eq!(listener.accept().unwrap_err().kind(), ErrorKind::WouldBlock);
    }

    #[test]
    fn failed_connect_releases_prepared_resources() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        drop(listener);
        let dropped = AtomicBool::new(false);
        struct Prepared<'a>(&'a AtomicBool);
        impl Drop for Prepared<'_> {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }
        let result = connect_prepared(address, Duration::from_secs(1), || Ok(Prepared(&dropped)));
        assert!(result.is_err());
        assert!(dropped.load(Ordering::Acquire));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{sync::mpsc, time::Instant};

    fn partial_packet(payload: Option<&'static [u8]>, shared: bool, coalesced: bool) {
        for (cached, prefix) in [(false, false), (true, false), (true, true)] {
            partial_packet_with_cache(payload, shared, coalesced, cached, prefix);
        }
    }

    fn partial_packet_with_cache(
        payload: Option<&'static [u8]>,
        shared: bool,
        coalesced: bool,
        cached: bool,
        prefix: bool,
    ) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = format!("ucx://{}", listener.local_addr().unwrap());
        let (release, waiting) = mpsc::channel();
        let server = thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            let connection = Connection::handshake(stream, Duration::from_secs(3), true).unwrap();
            let layout = if coalesced {
                Layout::new(vec![3, 2, 4, 2], vec![3, 4, 4]).unwrap()
            } else {
                Layout::new(vec![3; 3], vec![3; 3]).unwrap()
            };
            connection.send_bytes(&layout.counts()).unwrap();
            connection.send_bytes(&layout.encoded_lengths()).unwrap();
            connection.send_bytes(b"one").unwrap();
            if prefix {
                connection
                    .send_bytes(if coalesced { b"good" } else { b"one" })
                    .unwrap();
            }
            if let Some(payload) = payload {
                connection.send_bytes(payload).unwrap();
            }
            let _ = waiting.recv_timeout(Duration::from_secs(3));
        });
        let mut connection = Connection::connect(&endpoint, Duration::from_secs(3)).unwrap();
        if coalesced {
            connection.receive_target = 4;
        }
        if cached {
            connection.payload_cache = Some(Arc::new(BufferPool::new("test.pool", 16)));
        }
        connection.timeout = Duration::from_millis(200);
        let started = Instant::now();
        let failed = if shared {
            connection.receive_shared(Duration::from_secs(1)).is_err()
        } else {
            connection.receive(Duration::from_secs(1)).is_err()
        };
        let elapsed = started.elapsed();
        let _ = release.send(());
        drop(connection);
        server.join().unwrap();
        assert!(failed);
        assert!(elapsed < Duration::from_secs(2));
    }

    #[test]
    fn incomplete_packet_cancels_remaining_receives() {
        partial_packet(None, false, false);
    }

    #[test]
    fn short_frame_cancels_remaining_receives() {
        partial_packet(Some(b"no"), false, false);
    }

    #[test]
    fn registered_receive_slab_drains_on_short_or_incomplete_payload() {
        partial_packet(None, true, false);
        partial_packet(Some(b"no"), true, false);
    }

    #[test]
    fn coalesced_receive_drains_on_short_or_incomplete_messages() {
        partial_packet(None, true, true);
        partial_packet(Some(b"no"), true, true);
    }

    #[test]
    fn oversized_receive_never_publishes_a_partial_slab() {
        partial_packet(Some(b"too-long"), true, false);
        partial_packet(Some(b"too-long"), true, true);
    }

    #[test]
    fn padded_snapshots_recycle_after_send_and_preserve_varying_payload_lengths() {
        let lengths = [256 * 1024, 384 * 1024, 128 * 1024];
        let capacity = 512 * 1024;
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = format!("ucx://{}", listener.local_addr().unwrap());
        let server = thread::spawn(move || {
            let (socket, _) = listener.accept().unwrap();
            let mut connection =
                Connection::handshake(socket, Duration::from_secs(5), true).unwrap();
            for (round, length) in lengths.into_iter().enumerate() {
                let packet = connection
                    .receive_shared(Duration::from_secs(5))
                    .unwrap()
                    .unwrap();
                assert_eq!(packet[0].as_ref(), b"header");
                assert_eq!(packet[1].len() + packet[3].len(), length);
                assert!(packet[2].is_empty());
                assert!(
                    packet[1..]
                        .iter()
                        .all(|frame| frame.iter().all(|&b| b == round as u8))
                );
                connection.send_frames(&packet).unwrap();
            }
        });
        let mut connection = Connection::connect(&endpoint, Duration::from_secs(5)).unwrap();
        let pool = BufferPool::new("test.pool", capacity);
        let mut pointer = None;
        for (round, length) in lengths.into_iter().enumerate() {
            let mut bytes = pool.take_reserved(capacity);
            if let Some(previous) = pointer.replace(bytes.as_ptr()) {
                assert_eq!(previous, bytes.as_ptr());
            }
            bytes.resize(length, 0);
            bytes.fill(round as u8);
            let mut outbound = vec![Frame::Owned(b"header".to_vec())];
            outbound.extend(Frame::split_payload(bytes, &[length / 2, 0, length / 2]).unwrap());
            outbound[3].register_spare(capacity).unwrap();
            let reply = connection.call(outbound, Some(&pool)).unwrap();
            assert_eq!(reply[1].len() + reply[3].len(), length);
            assert!(
                reply[1..]
                    .iter()
                    .all(|frame| frame.iter().all(|&b| b == round as u8))
            );
        }
        server.join().unwrap();
    }

    #[test]
    fn received_columns_share_one_payload_slab_and_keep_empty_frames_independent() {
        shared_packet(0);
    }

    #[test]
    fn coalesced_messages_restore_shared_columns_across_wire_boundaries() {
        shared_packet(768 * 1024);
    }

    fn shared_packet(target: usize) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = format!("ucx://{}", listener.local_addr().unwrap());
        let server = thread::spawn(move || {
            let (socket, _) = listener.accept().unwrap();
            let mut connection = Connection::finish_handshake(
                Channel::open().unwrap(),
                socket,
                Duration::from_secs(5),
                true,
                target,
            )
            .unwrap();
            assert_eq!(connection.send_target, target);
            assert_eq!(connection.receive_target, target);
            let packet = connection
                .receive_shared(Duration::from_secs(5))
                .unwrap()
                .unwrap();
            assert_eq!(packet[0].as_ref(), b"header");
            assert!(matches!(&packet[2], Frame::Owned(bytes) if bytes.is_empty()));
            let (
                Frame::Shared {
                    owner: first,
                    range: a,
                    ..
                },
                Frame::Shared {
                    owner: second,
                    range: b,
                    ..
                },
            ) = (&packet[1], &packet[3])
            else {
                panic!("payload was copied into separate frames");
            };
            assert!(Arc::ptr_eq(first, second));
            assert_eq!(a, &(0..1024 * 1024));
            assert_eq!(b, &(1024 * 1024..3 * 1024 * 1024));
            assert_eq!(first.len(), 3 * 1024 * 1024);
            connection.send_frames(&packet).unwrap();
        });
        let (channel, stream) = connect_prepared(
            endpoint.strip_prefix("ucx://").unwrap().parse().unwrap(),
            Duration::from_secs(5),
            Channel::open,
        )
        .unwrap();
        let mut connection =
            Connection::finish_handshake(channel, stream, Duration::from_secs(5), false, target)
                .unwrap();
        assert_eq!(connection.send_target, target);
        assert_eq!(connection.receive_target, target);
        let input = vec![
            b"header".to_vec(),
            vec![17; 1024 * 1024],
            vec![],
            vec![29; 2 * 1024 * 1024],
        ];
        let lengths: Vec<_> = input.iter().skip(1).map(Vec::len).collect();
        let slab: Vec<_> = input.iter().skip(1).flatten().copied().collect();
        let pointer = slab.as_ptr();
        let mut outbound = vec![Frame::Owned(input[0].clone())];
        outbound.extend(Frame::split_payload(slab, &lengths).unwrap());
        let buffers = BufferPool::default();
        let reply = connection.call(outbound, Some(&buffers)).unwrap();
        assert_eq!(
            reply.iter().map(AsRef::as_ref).collect::<Vec<_>>(),
            input.iter().map(Vec::as_slice).collect::<Vec<_>>()
        );
        if target > 0 {
            let (Frame::Shared { owner: a, .. }, Frame::Shared { owner: b, .. }) =
                (&reply[1], &reply[3])
            else {
                panic!("client copied shared response columns");
            };
            assert!(Arc::ptr_eq(a, b));
            assert_eq!(Arc::strong_count(a), 2);
            assert!(matches!(&reply[2], Frame::Owned(bytes) if bytes.is_empty()));
        } else {
            assert!(reply.iter().all(|frame| matches!(frame, Frame::Owned(_))));
        }
        let recycled = buffers.take(lengths.iter().sum());
        assert_eq!(recycled.as_ptr(), pointer);
        server.join().unwrap();
        drop(connection);
        // Reply owners are independent of both peers and of the recycled send
        // allocation. The final output stage may consume them after teardown.
        assert_eq!(
            reply.into_iter().map(Frame::into_owned).collect::<Packet>(),
            input
        );
    }

    fn stopped_receiver(target: usize) -> (Connection, mpsc::Sender<()>, JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = format!("ucx://{}", listener.local_addr().unwrap());
        let (release, waiting) = mpsc::channel();
        let server = thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            let mut connection =
                Connection::handshake(stream, Duration::from_secs(3), true).unwrap();
            connection.receive_target = target;
            let layout = connection
                .receive_layout(Duration::from_secs(3))
                .unwrap()
                .unwrap();
            assert_eq!(layout.logical.len(), 4);
            let _ = waiting.recv_timeout(Duration::from_secs(3));
        });
        let mut connection = Connection::connect(&endpoint, Duration::from_secs(3)).unwrap();
        connection.send_target = target;
        connection.timeout = Duration::from_millis(200);
        (connection, release, server)
    }

    #[test]
    fn stopped_receiver_cancels_posted_sends() {
        let (mut connection, release, server) = stopped_receiver(0);
        let packet: Packet = (0..4).map(|_| vec![0; 16 * 1024 * 1024]).collect();
        let first_payload_address = packet[1].as_ptr();
        let buffers = BufferPool::default();
        let started = Instant::now();
        let result = connection.call(packet, Some(&buffers));
        let elapsed = started.elapsed();
        assert!(result.is_err());
        let mut reused = buffers.take(16 * 1024 * 1024);
        assert_eq!(reused.as_ptr(), first_payload_address);
        reused.resize(16 * 1024 * 1024, 91);
        let _ = release.send(());
        drop(connection);
        server.join().unwrap();
        assert!(elapsed < Duration::from_secs(2));
        assert!(reused.iter().all(|byte| *byte == 91));
    }

    #[test]
    fn registered_request_slab_recycles_only_after_cancel_and_unmap() {
        let (mut connection, release, server) = stopped_receiver(8 * 1024 * 1024);
        let size = 48 * 1024 * 1024;
        let bytes = vec![7; size];
        let pointer = bytes.as_ptr();
        let mut packet = vec![Frame::Owned(vec![1])];
        packet.extend(Frame::split_payload(bytes, &[size / 3; 3]).unwrap());
        let buffers = BufferPool::new("test.pool", size);
        let result = connection.call(packet, Some(&buffers));
        assert!(result.is_err());
        let mut reused = buffers.take(size);
        assert_eq!(reused.as_ptr(), pointer);
        reused.resize(size, 91);
        let _ = release.send(());
        drop(connection);
        server.join().unwrap();
        assert!(reused.iter().all(|byte| *byte == 91));
    }

    #[test]
    fn shared_storage_views_remain_owned_until_cancelled_send_drains() {
        let (connection, release, server) = stopped_receiver(0);
        let owner = Arc::new(vec![17; 16 * 1024 * 1024]);
        let weak = Arc::downgrade(&owner);
        let frames: Vec<_> = (0..4)
            .map(|_| crate::buffers::Frame::shared(Arc::clone(&owner), 0..owner.len()))
            .collect();
        drop(owner); // Simulate storage clear while transport holds its views.
        let result = connection.send_frames(&frames);
        assert!(result.is_err());
        assert!(weak.upgrade().is_some());
        assert!(frames[0].iter().all(|&byte| byte == 17));
        let pool = BufferPool::default();
        for frame in frames {
            frame.recycle(&pool);
        }
        assert!(weak.upgrade().is_none());
        let _ = release.send(());
        drop(connection);
        server.join().unwrap();
    }
    #[test]
    fn completed_requests_reuse_send_memory_without_aliasing_replies() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = format!("ucx://{}", listener.local_addr().unwrap());
        let sizes = [1024 * 1024, 512 * 1024, 1024 * 1024];
        let server = thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            let mut connection =
                Connection::handshake(stream, Duration::from_secs(5), true).unwrap();
            let cache = Arc::new(BufferPool::new("test.pool", sizes[0]));
            connection.payload_cache = Some(Arc::clone(&cache));
            let mut first_receive = None;
            let mut retained = vec![];
            for (index, size) in sizes.into_iter().enumerate() {
                let packet = connection
                    .receive_shared(Duration::from_secs(5))
                    .unwrap()
                    .unwrap();
                assert_eq!(packet.len(), 2);
                assert_eq!(packet[1].len(), size);
                assert!(packet[1].iter().all(|byte| *byte == index as u8 + 11));
                let window = connection.payload_window.as_ref().unwrap();
                let address = window.address();
                assert_eq!(*first_receive.get_or_insert(address), address);
                connection.send_frames(&packet).unwrap();
                retained.push(packet);
            }
            drop(connection);
            assert!(cache.reserve(sizes[0]).is_some());
            for (index, packet) in retained.iter().enumerate() {
                assert!(packet[1].iter().all(|byte| *byte == index as u8 + 11));
            }
        });
        let mut connection = Connection::connect(&endpoint, Duration::from_secs(5)).unwrap();
        let buffers = BufferPool::default();
        let mut first_address = None;
        let mut replies = Vec::new();
        for (index, size) in sizes.into_iter().enumerate() {
            let mut bytes = buffers.take(size);
            let address = bytes.as_ptr();
            assert_eq!(*first_address.get_or_insert(address), address);
            bytes.resize(size, index as u8 + 11);
            replies.push(
                connection
                    .call(vec![vec![1], bytes], Some(&buffers))
                    .unwrap(),
            );
        }
        server.join().unwrap();
        drop(connection);
        let mut reused = buffers.take(sizes[0]);
        reused.resize(sizes[0], 99);
        for (index, reply) in replies.iter().enumerate() {
            assert_eq!(reply[1].len(), sizes[index]);
            assert!(reply[1].iter().all(|byte| *byte == index as u8 + 11));
        }
    }

    #[test]
    fn cached_receives_preserve_ragged_payloads_with_one_or_two_slots() {
        let frame_bytes = 2 * 1024 * 1024 + 17;
        let lengths = [3, frame_bytes, 0, 17, frame_bytes - 1, 1, frame_bytes];
        for slots in [1, 2] {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let endpoint = format!("ucx://{}", listener.local_addr().unwrap());
            let server = thread::spawn(move || {
                let (socket, _) = listener.accept().unwrap();
                let mut connection =
                    Connection::handshake(socket, Duration::from_secs(5), true).unwrap();
                let layout = Layout::new(lengths.to_vec(), lengths.to_vec()).unwrap();
                for round in 0..3 {
                    connection.send_bytes(&layout.counts()).unwrap();
                    connection.send_bytes(&layout.encoded_lengths()).unwrap();
                    for (index, &length) in lengths.iter().enumerate() {
                        connection
                            .send_bytes(&vec![(round * 10 + index) as u8; length])
                            .unwrap();
                    }
                }
                let mut ack = [0];
                check(connection.receive_bytes(&mut ack, Duration::from_secs(5))).unwrap();
                assert_eq!(ack, [91]);
            });
            let mut connection = Connection::connect(&endpoint, Duration::from_secs(5)).unwrap();
            let cache = Arc::new(BufferPool::new("test.pool", slots * frame_bytes));
            connection.payload_cache = Some(Arc::clone(&cache));
            let mut retained = Vec::new();
            for _ in 0..3 {
                retained.push(
                    connection
                        .receive_shared(Duration::from_secs(5))
                        .unwrap()
                        .unwrap(),
                );
                let window = connection.payload_window.as_ref().unwrap();
                assert!(window.region.send_buffer(0..slots * frame_bytes).is_ok());
                assert!(cache.reserve(1).is_none());
            }
            connection.send_bytes(&[91]).unwrap();
            let address = connection.payload_window.as_ref().unwrap().address();
            connection.prepare_payload_window(frame_bytes, 1).unwrap();
            assert_eq!(connection.payload_window.as_ref().unwrap().slots, 1);
            assert_eq!(
                connection.payload_window.as_ref().unwrap().address(),
                address
            );
            assert!(cache.reserve(1).is_none());
            connection.prepare_payload_window(frame_bytes, 2).unwrap();
            assert_eq!(connection.payload_window.as_ref().unwrap().slots, slots);
            assert_eq!(
                connection.payload_window.as_ref().unwrap().address(),
                address
            );
            drop(connection);
            assert!(cache.reserve(slots * frame_bytes).is_some());
            server.join().unwrap();
            for (round, packet) in retained.iter().enumerate() {
                for (index, frame) in packet.iter().enumerate() {
                    assert_eq!(frame.len(), lengths[index]);
                    assert!(frame.iter().all(|&byte| byte == (round * 10 + index) as u8));
                }
            }
        }
    }
}
