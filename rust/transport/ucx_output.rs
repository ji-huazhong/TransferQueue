// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

//! GET receive windows: NIC ownership ends before an immutable CPU lease starts.
use super::*;
use crate::{
    copy_executor::CopyExecutor,
    output::{ReadError, WriteGrant},
};
use std::{
    collections::VecDeque,
    mem::MaybeUninit,
    panic::{AssertUnwindSafe, catch_unwind},
    sync::mpsc,
};

/// Consume exclusive destinations in payload order, splitting only mutable
/// slices. Each byte can be handed to exactly one copy task.
struct Destinations<'a>(VecDeque<&'a mut [MaybeUninit<u8>]>);
impl<'a> Destinations<'a> {
    fn take(&mut self, length: usize) -> Result<Vec<&'a mut [MaybeUninit<u8>]>> {
        let mut remaining = length;
        let mut slices = vec![];
        while remaining > 0 {
            let slice = self.0.pop_front().ok_or("stream exceeds output")?;
            let count = remaining.min(slice.len());
            let (part, tail) = slice.split_at_mut(count);
            if !tail.is_empty() {
                self.0.push_front(tail);
            }
            if !part.is_empty() {
                slices.push(part);
            }
            remaining -= count;
        }
        Ok(slices)
    }
    fn finished(&self) -> bool {
        self.0.iter().all(|slice| slice.is_empty())
    }
}

fn copied(ticket: mpsc::Receiver<Result<()>>) -> Result<()> {
    let span = trace::Span::new("ucx.window_wait_copy", 0);
    let result = ticket
        .recv()
        .map_err(|_| "stream copy stopped".to_string())?;
    span.finish(i32::from(result.is_err()));
    result
}

#[cfg(test)]
mod put_receive_probe {
    use super::*;
    include!("../../scripts/diagnostics/put_receive_probe.rs");
}

impl Connection {
    pub fn call_into(
        &mut self,
        packet: Vec<Frame>,
        buffers: Option<&Arc<BufferPool>>,
        grant: WriteGrant,
        copies: &CopyExecutor,
    ) -> std::result::Result<(), ReadError> {
        if self.channel.1 {
            return self.call_rma(packet, buffers, grant, copies);
        }
        let buffers = buffers.map(Arc::as_ref);
        if self.window_bytes == 0 {
            return grant.write_packet(self.call(packet, buffers)?, copies);
        }
        let _context = self.exchange_context();
        self.send_request(packet, buffers)?;
        let layout = self
            .receive_layout(self.timeout)?
            .ok_or("UCX response timeout".to_string())?;
        // A legal legacy packet may exceed the negotiated coalescing target
        // when the descriptor count limit required sender fallback. Preserve
        // compatibility through the normal bounded packet path in that case.
        if layout.wire.iter().skip(1).any(|&n| n > self.window_bytes) {
            return grant.write_packet(self.receive_shared_layout(layout)?, copies);
        }
        let mut header = vec![0; layout.wire[0]];
        let status = self.receive_bytes(&mut header, self.timeout);
        check(status)?;
        // SAFETY: metadata validation supplies disjoint, complete output slices.
        // receive_output checks every wire length, consumes every target once,
        // and joins all copying on both success and failure. Success publishes
        // only after exact receive completion and full initialization.
        unsafe {
            grant.write_stream(&header, &layout.logical[1..], |slices| {
                self.receive_output(&layout.wire[1..], slices, copies)
            })
        }
    }

    fn receive_output(
        &mut self,
        lengths: &[usize],
        slices: Vec<&mut [MaybeUninit<u8>]>,
        copies: &CopyExecutor,
    ) -> Result<()> {
        if lengths.iter().any(|&n| n > 0) && self.output_windows.is_empty() {
            let allocation =
                trace::Span::new("ucx.output_window_allocate", (2 * self.window_bytes) as u64);
            for _ in 0..2 {
                let bytes = Arc::new(crate::copy_executor::page_copy::zeroed_window(
                    self.window_bytes,
                )?);
                self.output_windows
                    .push(registered::RegisteredRegion::owned(
                        Arc::clone(&self.channel),
                        bytes,
                        0..self.window_bytes,
                    )?);
            }
            allocation.finish(0);
        }
        let mut destinations = Destinations(slices.into());
        let mut outstanding: VecDeque<mpsc::Receiver<Result<()>>> = VecDeque::new();
        let context = trace::context();
        copies.scope(|scope| -> Result<()> {
            let mut index = 0;
            for (wire_index, &length) in lengths.iter().enumerate() {
                // Empty wire messages still require a receive, but do not
                // consume a window or CPU task. Coalesced mode omits them.
                if length == 0 {
                    let mut diagnostic = TransferTrace::new(1);
                    let empty = Buffer {
                        data: NonNull::<u8>::dangling().as_ptr().cast(),
                        length: 0,
                        region: std::ptr::null_mut(),
                    };
                    let status = unsafe {
                        tq_ucx_recvv(
                            self.channel.as_ptr(),
                            &empty,
                            1,
                            self.timeout.as_secs_f64(),
                            diagnostic.frames_ptr(),
                            diagnostic.progress_ptr(),
                        )
                    };
                    diagnostic.emit_at(true, Some(0), [0], status, wire_index + 1);
                    check(status)?;
                    continue;
                }
                if outstanding.len() == 2 {
                    copied(outstanding.pop_front().unwrap())?;
                }
                let window = &mut self.output_windows[index % 2];
                window.bytes_mut()?; // Reject mutation while a copy lease exists.
                let buffer = window.send_buffer(0..length)?;
                let mut diagnostic = TransferTrace::new(1);
                // C validates exact length and drains all requests on failure.
                // No CPU holds the writable slot until this call completes.
                let status = unsafe {
                    tq_ucx_recvv(
                        self.channel.as_ptr(),
                        &buffer,
                        1,
                        self.timeout.as_secs_f64(),
                        diagnostic.frames_ptr(),
                        diagnostic.progress_ptr(),
                    )
                };
                diagnostic.emit_at(true, Some(0), [length], status, wire_index + 1);
                check(status)?;
                let targets = destinations.take(length)?;
                let lease = window.shared_bytes();
                let (done, ticket) = mpsc::channel();
                let queued = if crate::copy_observation::enabled() {
                    trace::now()
                } else {
                    0
                };
                scope.spawn(move |_| {
                    let _context = trace::enter(context);
                    crate::copy_observation::ready_wait(
                        "ucx.copy_dispatch_wait",
                        queued,
                        if queued == 0 { 0 } else { trace::id() },
                        length,
                        targets.len(),
                    );
                    let result = catch_unwind(AssertUnwindSafe(|| {
                        copies.scatter(&lease[..length], targets, None, "output.copy_worker")
                    }))
                    .unwrap_or_else(|_| Err("stream copy panicked".into()));
                    // Read ownership is released before the slot is reusable.
                    drop(lease);
                    let _ = done.send(result);
                });
                outstanding.push_back(ticket);
                index += 1;
            }
            for ticket in outstanding.drain(..) {
                copied(ticket)?;
            }
            if !destinations.finished() {
                return Err("stream omitted output bytes".into());
            }
            Ok(())
        })??;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        output::BatchOutput,
        protocol::{Field, Response},
    };
    const WINDOW: usize = 64 * 1024;

    fn fixture(empty: bool) -> (Arc<BatchOutput>, Vec<String>, Vec<Frame>, Vec<Vec<u8>>) {
        let keys = vec!["same".into(), "other".into(), "same".into(), "last".into()];
        let order = vec![2, 0, 3, 1];
        let sizes = if empty {
            vec![vec![0; 4]; 2]
        } else {
            vec![vec![WINDOW + 19; 4], vec![13, 0, WINDOW + 7, 2]]
        };
        let fields: Vec<_> = sizes
            .iter()
            .enumerate()
            .map(|(col, sizes)| Field {
                name: format!("f{col}"),
                kind: "tensor".into(),
                dtype: "uint8".into(),
                shapes: sizes.iter().map(|&n| vec![n]).collect(),
                sizes: sizes.clone().into(),
            })
            .collect();
        let expected: Vec<Vec<u8>> = sizes
            .iter()
            .enumerate()
            .map(|(col, sizes)| {
                sizes
                    .iter()
                    .enumerate()
                    .flat_map(|(row, &n)| vec![(col * 41 + row) as u8; n])
                    .collect()
            })
            .collect();
        let out = Arc::new(
            BatchOutput::mapped(keys, fields.clone(), vec![(0, 4)], Some(order.clone())).unwrap(),
        );
        let request = vec!["same".into(), "same".into(), "last".into(), "other".into()];
        let mut response = Response {
            keys: request.clone(),
            fields: fields
                .iter()
                .map(|f| Field {
                    sizes: order.iter().map(|&r| f.sizes[r]).collect(),
                    shapes: order.iter().map(|&r| f.shapes[r].clone()).collect(),
                    ..f.clone()
                })
                .collect(),
            ..Response::default()
        };
        let lengths: Vec<_> = response
            .fields
            .iter()
            .map(|f| f.sizes.iter().sum())
            .collect();
        let payload: Vec<u8> = sizes
            .iter()
            .enumerate()
            .flat_map(|(col, sizes)| {
                order
                    .iter()
                    .flat_map(move |&row| vec![(col * 41 + row) as u8; sizes[row]])
            })
            .collect();
        response.compact();
        let mut packet = vec![Frame::Owned(rmp_serde::to_vec_named(&response).unwrap())];
        packet.extend(Frame::split_payload(payload, &lengths).unwrap());
        (out, request, packet, expected)
    }

    fn connect(address: SocketAddr) -> Connection {
        let (channel, socket) =
            connect_prepared(address, Duration::from_secs(5), Channel::open).unwrap();
        let mut conn =
            Connection::finish_handshake(channel, socket, Duration::from_secs(5), false, WINDOW)
                .unwrap();
        conn.window_bytes = WINDOW;
        conn
    }

    #[test]
    fn streamed_get_reuses_registered_windows_across_ragged_and_empty_outputs() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let server = thread::spawn(move || {
            let (socket, _) = listener.accept().unwrap();
            let mut conn = Connection::finish_handshake(
                Channel::open().unwrap(),
                socket,
                Duration::from_secs(5),
                true,
                WINDOW,
            )
            .unwrap();
            for empty in [false, false, true] {
                conn.receive(Duration::from_secs(5)).unwrap().unwrap();
                conn.send_frames(&fixture(empty).2).unwrap();
            }
        });
        let mut conn = connect(address);
        let copies = CopyExecutor::new(2).unwrap();
        let mut windows = None;
        let mut retained = vec![];
        for empty in [false, false, true] {
            let (out, keys, _, expected) = fixture(empty);
            conn.call_into(
                vec![Frame::Owned(b"request".to_vec())],
                None,
                out.begin(0, &keys).unwrap(),
                &copies,
            )
            .unwrap();
            let result = out.finish().unwrap();
            assert_eq!(result, expected);
            retained.push((result, expected));
            let pointers: Vec<_> = conn
                .output_windows
                .iter()
                .map(|w| {
                    let lease = w.shared_bytes();
                    assert_eq!(Arc::strong_count(&lease), 2);
                    lease.as_ptr() as usize
                })
                .collect();
            assert_eq!(pointers.len(), 2);
            assert_eq!(*windows.get_or_insert(pointers.clone()), pointers);
        }
        let leases: Vec<_> = conn
            .output_windows
            .iter()
            .map(|w| Arc::downgrade(&w.shared_bytes()))
            .collect();
        drop(conn);
        server.join().unwrap();
        assert!(leases.iter().all(|w| w.upgrade().is_none()));
        for (actual, expected) in retained {
            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn streamed_get_drains_copy_leases_on_short_oversized_and_missing_later_messages() {
        for bad_length in [None, Some(WINDOW - 1), Some(WINDOW + 1)] {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let address = listener.local_addr().unwrap();
            let (release, wait) = mpsc::channel();
            let server = thread::spawn(move || {
                let (socket, _) = listener.accept().unwrap();
                let mut conn = Connection::finish_handshake(
                    Channel::open().unwrap(),
                    socket,
                    Duration::from_secs(3),
                    true,
                    WINDOW,
                )
                .unwrap();
                conn.receive(Duration::from_secs(3)).unwrap().unwrap();
                let packet = fixture(false).2;
                let (layout, runs) = packet_wire::plan(&packet, WINDOW).unwrap();
                conn.send_bytes(&layout.counts()).unwrap();
                conn.send_bytes(&layout.encoded_lengths()).unwrap();
                conn.send_bytes(&packet[0]).unwrap();
                conn.send_bytes(runs[1].bytes(&packet)).unwrap();
                if let Some(n) = bad_length {
                    let _ = conn.send_bytes(&vec![17; n]);
                }
                let _ = wait.recv_timeout(Duration::from_secs(3));
            });
            let mut conn = connect(address);
            conn.timeout = Duration::from_millis(300);
            let (out, keys, _, _) = fixture(false);
            assert!(
                conn.call_into(
                    vec![Frame::Owned(b"request".to_vec())],
                    None,
                    out.begin(0, &keys).unwrap(),
                    &CopyExecutor::new(2).unwrap()
                )
                .is_err()
            );
            assert!(out.finish().is_err());
            // A failed native receive and every prior CPU consumer have ended.
            for window in &mut conn.output_windows {
                window.bytes_mut().unwrap().fill(91);
            }
            let leases: Vec<_> = conn
                .output_windows
                .iter()
                .map(|w| Arc::downgrade(&w.shared_bytes()))
                .collect();
            let _ = release.send(());
            drop(conn);
            server.join().unwrap();
            assert!(leases.iter().all(|w| w.upgrade().is_none()));
        }
    }
}
