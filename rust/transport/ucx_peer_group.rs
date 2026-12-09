// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

//! A group of peer endpoints stays on one RPC owner, even with a shared worker.
use super::*;
use crate::transport::OutputRequest;

pub(crate) struct PeerGroup {
    // Peers share one owner's error boundary and registration authorization;
    // they must not escape to independently scheduled RPC threads.
    peers: Vec<Option<Connection>>,
    endpoints: Vec<String>,
    channel: Arc<Channel>,
    targets: Option<std::rc::Rc<rma::Targets>>,
    timeout: Duration,
    target: usize,
    budget: rma::Budget,
    trace_id: u64,
}

impl PeerGroup {
    #[cfg(test)]
    pub fn connect(endpoints: &[String], timeout: Duration, bytes: usize) -> Result<Self> {
        Self::connect_with_context(endpoints, timeout, bytes, &SharedContext::default())
    }

    pub fn connect_with_context(
        endpoints: &[String],
        timeout: Duration,
        bytes: usize,
        context: &SharedContext,
    ) -> Result<Self> {
        require_rdma_tls()?;
        if endpoints.is_empty() || endpoints.len() > 64 {
            return Err("RMA group requires 1..64 peers".into());
        }
        let budget = rma::Budget::new(bytes)?;
        let target =
            packet_wire::configured_target(std::env::var("TQ_UCX_COALESCE_BYTES").ok().as_deref())?
                .min(bytes);
        Ok(Self {
            peers: (0..endpoints.len()).map(|_| None).collect(),
            endpoints: endpoints.to_vec(),
            // A native owner handle without an endpoint. All actual peer
            // channels share this worker; no spare network connection exists.
            channel: Arc::new(context.open_channel()?),
            targets: None,
            timeout,
            target,
            budget,
            trace_id: trace::id(),
        })
    }

    pub fn prepare_receive(&mut self, deadline: std::time::Instant) -> Result<()> {
        rma::Targets::get_or_create(&mut self.targets, &self.channel, self.budget)?.map_all()?;
        for peer in self.peers.iter().flatten() {
            let remaining = deadline
                .checked_duration_since(std::time::Instant::now())
                .ok_or("connection preparation timeout")?;
            peer.channel.flush(remaining.min(self.timeout))?;
        }
        Ok(())
    }

    fn prepare_peer(&mut self, index: usize) -> Result<()> {
        let slot = self.peers.get_mut(index).ok_or("invalid peer index")?;
        if slot.is_some() {
            return Ok(());
        }
        let address = self.endpoints[index]
            .strip_prefix("ucx://")
            .ok_or("expected ucx://host:port")?
            .to_socket_addrs()
            .map_err(|e| e.to_string())?
            .next()
            .ok_or("empty UCX address")?;
        let (channel, stream) = connect_prepared(address, self.timeout, || {
            let mut error = std::ptr::null();
            let channel =
                NonNull::new(unsafe { tq_ucx_open_peer(self.channel.as_ptr(), &mut error) })
                    .ok_or_else(|| unsafe {
                        CStr::from_ptr(error).to_string_lossy().into_owned()
                    })?;
            Ok(Channel(channel, true))
        })?;
        let mut peer =
            Connection::finish_handshake(channel, stream, self.timeout, false, self.target)?;
        peer.rma_budget = Some(self.budget);
        *slot = Some(peer);
        Ok(())
    }

    pub fn call(
        &mut self,
        peer: usize,
        packet: Vec<Frame>,
        buffers: Option<&BufferPool>,
    ) -> Result<Vec<Frame>> {
        // Lazy mode must not contact an unrelated failed storage endpoint.
        // Explicit readiness still invokes a ping on every planned peer.
        self.prepare_peer(peer)?;
        self.peers[peer].as_mut().unwrap().call(packet, buffers)
    }

    pub fn call_into(
        &mut self,
        mut requests: Vec<OutputRequest>,
        buffers: Option<&Arc<BufferPool>>,
        copies: &crate::copy_executor::CopyExecutor,
    ) -> std::result::Result<(), crate::output::ReadError> {
        if requests.is_empty() || requests.iter().any(|r| r.endpoint >= self.peers.len()) {
            return Err("RMA output group requires valid peers".to_string().into());
        }
        let indexes: Vec<_> = requests
            .iter()
            .map(|r| r.endpoint)
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect();
        for &index in &indexes {
            self.prepare_peer(index)?;
        }
        for request in &mut requests {
            request.endpoint = indexes.binary_search(&request.endpoint).unwrap();
        }
        let mut peers: Vec<_> = self
            .peers
            .iter_mut()
            .enumerate()
            .filter(|(index, _)| indexes.binary_search(index).is_ok())
            .map(|(_, slot)| slot.as_mut().unwrap())
            .collect();
        let targets = rma::Targets::get_or_create(&mut self.targets, &self.channel, self.budget)?;
        rma::call_group(
            &mut peers,
            requests,
            buffers,
            targets,
            self.trace_id,
            copies,
        )
    }
}
