// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

#[cfg(any(feature = "ucx", test))]
mod probe_gate;
#[cfg(feature = "ucx")]
mod ucx;
#[cfg(feature = "ucx")]
pub(crate) use ucx::registered::{
    ReceiveLayout as RegisteredReceive, probe as ucx_registered_probe,
};
#[cfg(feature = "ucx")]
pub(crate) use ucx::registered_group::probe as ucx_registered_group_probe;
#[cfg(any(feature = "ucx", test))]
mod stream_layout;
#[cfg(any(feature = "ucx", test))]
mod ucx_packet;
mod zmq;
#[cfg(feature = "ucx")]
pub(crate) use ucx::stream::probe as ucx_stream_probe;

use crate::{
    Result,
    buffers::{BufferPool, Frame},
    server::Service,
};
use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread::JoinHandle,
    time::Duration,
};

pub enum Connection {
    Zmq(zmq::Connection),
    #[cfg(feature = "ucx")]
    Ucx(ucx::Connection),
}

/// One routed output authorization and its independent wire/trace identity.
pub(crate) struct OutputRequest {
    pub endpoint: usize,
    pub packet: Vec<Frame>,
    pub grant: crate::output::WriteGrant,
    pub context: crate::trace::Context,
    // Local admission credit shared by all peers of one grouped Read. Never
    // serialized or added across peers; None retains the owner's normal bound.
    pub read_bytes: Option<std::num::NonZeroUsize>,
}

/// Owns every connection used on one fixed RPC thread. Shared-worker peers
/// never escape separately; every transport uses the same bounded owner pool.
pub(crate) enum RpcOwner {
    Connections(Vec<Connection>),
    #[cfg(feature = "ucx")]
    Group(ucx::PeerGroup),
}

/// A native client shares transport resources; endpoint state stays RPC-owned.
#[derive(Default)]
pub(crate) struct OwnerContext {
    #[cfg(feature = "ucx")]
    ucx: ucx::SharedContext,
}

impl OwnerContext {
    pub(crate) fn close(&self) {
        #[cfg(feature = "ucx")]
        self.ucx.close();
    }
}

impl RpcOwner {
    pub fn prepare_receive(&mut self, _deadline: std::time::Instant) -> Result<()> {
        #[cfg(feature = "ucx")]
        if let Self::Group(group) = self {
            group.prepare_receive(_deadline)?;
        }
        Ok(())
    }

    pub fn connect(
        backend: &str,
        endpoints: &[String],
        timeout: Duration,
        bytes: usize,
        _context: &OwnerContext,
    ) -> Result<Self> {
        #[cfg(feature = "ucx")]
        if backend == "ucx-rma" {
            return ucx::PeerGroup::connect_with_context(endpoints, timeout, bytes, &_context.ucx)
                .map(Self::Group);
        }
        endpoints
            .iter()
            .map(|endpoint| Connection::connect_with_window(backend, endpoint, timeout, bytes))
            .collect::<Result<Vec<_>>>()
            .map(Self::Connections)
    }

    pub fn call(
        &mut self,
        endpoint: usize,
        packet: Vec<Frame>,
        buffers: Option<&BufferPool>,
    ) -> Result<Vec<Frame>> {
        match self {
            Self::Connections(connections) => connections
                .get_mut(endpoint)
                .ok_or_else(|| "invalid peer index".to_string())?
                .call(packet, buffers),
            #[cfg(feature = "ucx")]
            Self::Group(group) => group.call(endpoint, packet, buffers),
        }
    }

    pub fn call_into(
        &mut self,
        request: OutputRequest,
        buffers: Option<&Arc<BufferPool>>,
        copies: &crate::copy_executor::CopyExecutor,
    ) -> std::result::Result<(), crate::output::ReadError> {
        match self {
            Self::Connections(connections) => connections
                .get_mut(request.endpoint)
                .ok_or_else(|| "invalid peer index".to_string())?
                .call_into(request.packet, buffers, request.grant, copies),
            #[cfg(feature = "ucx")]
            Self::Group(group) => group.call_into(vec![request], buffers, copies),
        }
    }

    pub fn call_group(
        &mut self,
        _requests: Vec<OutputRequest>,
        _buffers: Option<&Arc<BufferPool>>,
        _copies: &crate::copy_executor::CopyExecutor,
    ) -> std::result::Result<(), crate::output::ReadError> {
        match self {
            #[cfg(feature = "ucx")]
            Self::Group(group) => group.call_into(_requests, _buffers, _copies),
            _ => Err("grouped output requires direct RMA".to_string().into()),
        }
    }
}

impl Connection {
    pub fn connect_with_window(
        backend: &str,
        endpoint: &str,
        timeout: Duration,
        _window_bytes: usize,
    ) -> Result<Self> {
        match backend {
            "zmq" => Ok(Self::Zmq(zmq::Connection::connect(endpoint, timeout)?)),
            #[cfg(feature = "ucx")]
            "ucx" | "ucx-rma" => Ok(Self::Ucx(ucx::Connection::connect_mode(
                endpoint,
                timeout,
                _window_bytes,
                backend == "ucx-rma",
            )?)),
            _ => Err(format!(
                "backend {backend:?} unavailable; UCX requires a build with --features ucx"
            )),
        }
    }
    pub fn call(
        &mut self,
        packet: Vec<Frame>,
        _buffers: Option<&BufferPool>,
    ) -> Result<Vec<Frame>> {
        match self {
            Self::Zmq(conn) => conn
                .call(packet)
                .map(|frames| frames.into_iter().map(Frame::Owned).collect()),
            #[cfg(feature = "ucx")]
            Self::Ucx(conn) => conn.call(packet, _buffers),
        }
    }

    pub fn call_into(
        &mut self,
        packet: Vec<Frame>,
        buffers: Option<&Arc<BufferPool>>,
        grant: crate::output::WriteGrant,
        copies: &crate::copy_executor::CopyExecutor,
    ) -> std::result::Result<(), crate::output::ReadError> {
        #[cfg(feature = "ucx")]
        if let Self::Ucx(conn) = self {
            return conn.call_into(packet, buffers, grant, copies);
        }
        let response = self.call(packet, buffers.map(Arc::as_ref))?;
        grant.write_packet(response, copies)
    }
}

pub struct Server {
    pub endpoint: String,
    stopping: Arc<AtomicBool>,
    thread: Option<JoinHandle<Result<()>>>,
}

impl Server {
    pub fn start(
        backend: &str,
        endpoint: &str,
        workers: usize,
        _cache_bytes: usize,
    ) -> Result<Self> {
        if !(1..=64).contains(&workers) {
            return Err("workers must be in 1..64".into());
        }
        let stopping = Arc::new(AtomicBool::new(false));
        let service = Arc::new(Service::default());
        Self::serve(backend, endpoint, workers, _cache_bytes, service, stopping)
    }

    fn serve(
        backend: &str,
        endpoint: &str,
        workers: usize,
        _cache_bytes: usize,
        service: Arc<Service>,
        stopping: Arc<AtomicBool>,
    ) -> Result<Self> {
        let (endpoint, thread) = match backend {
            "zmq" => zmq::serve(endpoint, workers, service, stopping.clone())?,
            #[cfg(feature = "ucx")]
            "ucx" => ucx::serve(endpoint, workers, service, stopping.clone(), _cache_bytes)?,
            _ => {
                return Err(format!(
                    "backend {backend:?} unavailable; UCX requires --features ucx"
                ));
            }
        };
        Ok(Self {
            endpoint,
            stopping,
            thread: Some(thread),
        })
    }
    pub fn close(&mut self) -> Result<()> {
        self.stopping.store(true, Ordering::Release);
        if let Some(thread) = self.thread.take() {
            thread
                .join()
                .map_err(|_| "server thread panicked".to_string())??;
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn with_service(backend: &str, service: Arc<Service>) -> Result<Self> {
        let endpoint = match backend {
            "zmq" => "tcp://127.0.0.1:*",
            "ucx" => "ucx://127.0.0.1:0",
            _ => return Err("unknown test backend".into()),
        };
        Self::serve(
            backend,
            endpoint,
            4,
            0,
            service,
            Arc::new(AtomicBool::new(false)),
        )
    }
}
impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.close();
    }
}
