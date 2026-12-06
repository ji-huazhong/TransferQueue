// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

use crate::{
    Result,
    buffers::Frame,
    protocol::{self, Packet},
    server::Service,
};
use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread::{self, JoinHandle},
    time::Duration,
};

pub struct Connection {
    socket: zmq::Socket,
}
impl Connection {
    pub fn connect(endpoint: &str, timeout: Duration) -> Result<Self> {
        let context = zmq::Context::new();
        let socket = context.socket(zmq::REQ).map_err(|e| e.to_string())?;
        socket.set_linger(0).map_err(|e| e.to_string())?;
        socket
            .set_sndtimeo(timeout.as_millis().min(i32::MAX as u128) as i32)
            .map_err(|e| e.to_string())?;
        socket
            .set_rcvtimeo(timeout.as_millis().min(i32::MAX as u128) as i32)
            .map_err(|e| e.to_string())?;
        socket
            .set_maxmsgsize(protocol::MAX_BYTES as i64)
            .map_err(|e| e.to_string())?;
        socket.connect(endpoint).map_err(|e| e.to_string())?;
        Ok(Self { socket })
    }
    pub fn call(&mut self, packet: Vec<Frame>) -> Result<Packet> {
        self.socket
            .send_multipart(packet.into_iter().map(Frame::into_owned), 0)
            .map_err(|e| e.to_string())?;
        let response = self.socket.recv_multipart(0).map_err(|e| e.to_string())?;
        protocol::validate_packet(&response)?;
        Ok(response)
    }
}

pub fn serve(
    endpoint: &str,
    workers: usize,
    service: Arc<Service>,
    stopping: Arc<AtomicBool>,
) -> Result<(String, JoinHandle<Result<()>>)> {
    let context = zmq::Context::new();
    let front = context.socket(zmq::ROUTER).map_err(|e| e.to_string())?;
    let back = context.socket(zmq::DEALER).map_err(|e| e.to_string())?;
    for socket in [&front, &back] {
        socket.set_linger(0).map_err(|e| e.to_string())?;
        socket.set_sndhwm(64).map_err(|e| e.to_string())?;
        socket.set_rcvhwm(64).map_err(|e| e.to_string())?;
        socket.set_sndtimeo(100).map_err(|e| e.to_string())?;
        socket
            .set_maxmsgsize(protocol::MAX_BYTES as i64)
            .map_err(|e| e.to_string())?;
    }
    front.bind(endpoint).map_err(|e| e.to_string())?;
    back.bind("inproc://workers").map_err(|e| e.to_string())?;
    let endpoint = front
        .get_last_endpoint()
        .map_err(|e| e.to_string())?
        .map_err(|_| "invalid endpoint".to_string())?;
    let mut pool = vec![];
    for _ in 0..workers {
        let context = context.clone();
        let service = service.clone();
        let stopping = stopping.clone();
        pool.push(thread::spawn(move || -> Result<()> {
            let socket = context.socket(zmq::REP).map_err(|e| e.to_string())?;
            socket.set_linger(0).map_err(|e| e.to_string())?;
            socket.set_rcvtimeo(100).map_err(|e| e.to_string())?;
            socket.set_sndtimeo(100).map_err(|e| e.to_string())?;
            socket
                .connect("inproc://workers")
                .map_err(|e| e.to_string())?;
            while !stopping.load(Ordering::Acquire) {
                match socket.recv_multipart(0) {
                    Ok(packet) => socket
                        .send_multipart(
                            service
                                .handle(packet, None)
                                .into_iter()
                                .map(|frame| frame.into_owned()),
                            0,
                        )
                        .map_err(|e| e.to_string())?,
                    Err(zmq::Error::EAGAIN) => continue,
                    Err(e) => return Err(e.to_string()),
                }
            }
            Ok(())
        }));
    }
    let thread = thread::spawn(move || {
        let result = (|| -> Result<()> {
            while !stopping.load(Ordering::Acquire) {
                #[cfg(test)]
                service.expire_column_groups();
                let mut items = [
                    front.as_poll_item(zmq::POLLIN),
                    back.as_poll_item(zmq::POLLIN),
                ];
                zmq::poll(&mut items, 10).map_err(|e| e.to_string())?;
                for (ready, from, to) in [
                    (items[0].is_readable(), &front, &back),
                    (items[1].is_readable(), &back, &front),
                ] {
                    if ready {
                        loop {
                            let frame = from.recv_msg(0).map_err(|e| e.to_string())?;
                            let more = from.get_rcvmore().map_err(|e| e.to_string())?;
                            to.send(frame, if more { zmq::SNDMORE } else { 0 })
                                .map_err(|e| e.to_string())?;
                            if !more {
                                break;
                            }
                        }
                    }
                }
            }
            Ok(())
        })();
        stopping.store(true, Ordering::Release);
        for worker in pool {
            worker
                .join()
                .map_err(|_| "ZMQ worker panicked".to_string())??;
        }
        result
    });
    Ok((endpoint, thread))
}
