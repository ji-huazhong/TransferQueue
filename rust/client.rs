// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

//! Bounded RPC workers. A connection or complete peer group stays on its owner thread.
use crate::{
    Result,
    buffers::{BufferPool, Frame},
    copy_executor::CopyExecutor,
    output::{ReadError, WriteGrant},
    protocol::{self, Packet},
    transport::{OutputRequest, RpcOwner},
};
use std::{
    collections::VecDeque,
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{Arc, Condvar, Mutex, mpsc},
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

struct Job {
    request: Work,
    context: crate::trace::Context,
    submitted: u64,
    deadline: Instant,
    result: ReplySender,
}

/// One batch-local wakeup shared by its output tickets. It carries no payload
/// or permits. Checking receivers under this mutex prevents a send from landing
/// between the readiness scan and the condvar wait.
#[derive(Default)]
pub(crate) struct CompletionSignal {
    lock: Mutex<()>,
    ready: Condvar,
}

impl CompletionSignal {
    pub(crate) fn wait<T>(&self, mut ready: impl FnMut() -> Option<T>) -> Result<T> {
        let mut guard = self.lock.lock().map_err(|e| e.to_string())?;
        loop {
            if let Some(value) = ready() {
                return Ok(value);
            }
            guard = self.ready.wait(guard).map_err(|e| e.to_string())?;
        }
    }

    fn notify(&self) {
        let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        self.ready.notify_all();
    }
}

/// Notify only after a result is sent or the last sender is disconnected. Drop
/// also covers cancellation and unwinding, so a ready-any waiter cannot sleep
/// forever when a worker exits without a result. Ordinary RPCs have no signal.
struct ReplySender {
    sender: Option<mpsc::Sender<std::result::Result<Reply, ReadError>>>,
    completion: Option<Arc<CompletionSignal>>,
}

impl ReplySender {
    fn send(mut self, result: std::result::Result<Reply, ReadError>) {
        let _ = self.sender.take().unwrap().send(result);
    }
}

impl Drop for ReplySender {
    fn drop(&mut self) {
        drop(self.sender.take());
        if let Some(completion) = &self.completion {
            completion.notify();
        }
    }
}

enum Work {
    Single {
        endpoint: usize,
        packet: Vec<Frame>,
        output: Option<OutputJob>,
    },
    Group(Vec<OutputRequest>, Arc<CopyExecutor>),
}

struct OutputJob {
    grant: WriteGrant,
    copies: Arc<CopyExecutor>,
}

enum Reply {
    Frames(Vec<Frame>),
    Written,
}

/// Dropping a ticket still drains its submitted work. Routing can return early
/// on a later submit/decode failure without leaving earlier RPCs detached.
pub struct PendingReply {
    receiver: Option<mpsc::Receiver<std::result::Result<Reply, ReadError>>>,
    ready: Option<std::result::Result<Reply, ReadError>>,
}

pub struct PendingWrite(PendingReply);

impl PendingWrite {
    pub(crate) fn probe_ready(&mut self) -> bool {
        self.0.probe_ready()
    }

    pub fn wait(self) -> std::result::Result<(), ReadError> {
        match self.0.receive()? {
            Reply::Written => Ok(()),
            Reply::Frames(_) => Err("unexpected output completion".to_string().into()),
        }
    }
}

impl PendingReply {
    fn new(receiver: mpsc::Receiver<std::result::Result<Reply, ReadError>>) -> Self {
        Self {
            receiver: Some(receiver),
            ready: None,
        }
    }

    /// Observe completion without releasing the result or its caller's credit.
    /// A routed request may cache some peers while waiting for the remaining ones.
    pub(crate) fn probe_ready(&mut self) -> bool {
        if self.ready.is_none() {
            self.ready = match self.receiver.as_ref().unwrap().try_recv() {
                Ok(reply) => Some(reply),
                Err(mpsc::TryRecvError::Empty) => return false,
                Err(mpsc::TryRecvError::Disconnected) => {
                    Some(Err("RPC worker stopped without a reply".to_string().into()))
                }
            };
            self.receiver.take();
        }
        true
    }

    pub fn wait(self) -> Result<Packet> {
        self.wait_frames()
            .map(|frames| frames.into_iter().map(Frame::into_owned).collect())
    }

    pub fn wait_frames(self) -> Result<Vec<Frame>> {
        match self.receive() {
            Ok(Reply::Frames(frames)) => Ok(frames),
            Ok(Reply::Written) => Err("unexpected packet completion".into()),
            Err(ReadError::Invalid(error)) => Err(error),
            Err(ReadError::Response(error)) => Err(error.message),
        }
    }

    fn receive(mut self) -> std::result::Result<Reply, ReadError> {
        if let Some(reply) = self.ready.take() {
            return reply;
        }
        self.receiver
            .take()
            .unwrap()
            .recv()
            .map_err(|_| "RPC worker stopped without a reply".to_string())?
    }
}

impl Drop for PendingReply {
    fn drop(&mut self) {
        if let Some(receiver) = self.receiver.take() {
            let _ = receiver.recv();
        }
    }
}

struct State {
    jobs: VecDeque<Job>,
    workers: Vec<JoinHandle<()>>,
    live: usize,
    busy: usize,
    closed: bool,
    preparation: Preparation,
}

enum Preparation {
    New,
    Connecting { remaining: usize, deadline: Instant },
    Ready,
    Failed(String),
}

struct Shared {
    pid: u32,
    backend: String,
    endpoints: Vec<String>,
    limit: usize,
    queue_capacity: usize,
    timeout: Duration,
    state: Mutex<State>,
    // Consumers wait only for jobs. Admission/readiness/shutdown waiters use
    // `available`, so a single job notification cannot wake the wrong class.
    jobs_ready: Condvar,
    available: Condvar,
    send_buffers: Option<Arc<BufferPool>>,
    receive_window_bytes: usize,
    context: crate::transport::OwnerContext,
}

#[derive(Clone)]
pub struct Client {
    shared: Arc<Shared>,
    // Workers retain Shared only. The last facade closes and joins the pool;
    // dropping any earlier facade cannot stop its siblings or create a cycle.
    _lifetime: Arc<PoolLifetime>,
    endpoint: usize,
}

struct PoolLifetime(Arc<Shared>);

impl Drop for PoolLifetime {
    fn drop(&mut self) {
        close_shared(&self.0);
    }
}

impl Client {
    #[cfg(test)]
    pub(crate) fn shares_owner(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.shared, &other.shared)
    }
    pub(crate) fn planned_owners(&self) -> usize {
        self.shared.limit
    }

    pub fn new(
        backend: String,
        endpoint: String,
        limit: usize,
        timeout: Duration,
        queue_capacity: usize,
        send_buffers: Option<Arc<BufferPool>>,
        receive_window_bytes: usize,
    ) -> Result<Self> {
        Self::new_peers(
            backend,
            vec![endpoint],
            limit,
            timeout,
            queue_capacity,
            send_buffers,
            receive_window_bytes,
        )
        .map(|mut peers| peers.remove(0))
    }

    pub(crate) fn new_peers(
        backend: String,
        endpoints: Vec<String>,
        limit: usize,
        timeout: Duration,
        queue_capacity: usize,
        send_buffers: Option<Arc<BufferPool>>,
        receive_window_bytes: usize,
    ) -> Result<Vec<Self>> {
        if !(1..=64).contains(&limit) || timeout.is_zero() {
            return Err("pool size must be 1..64 and timeout positive".into());
        }
        if !(1..=64).contains(&queue_capacity) {
            return Err("queue capacity must be in 1..64".into());
        }
        if endpoints.is_empty() {
            return Err("at least one storage endpoint is required".into());
        }
        let count = endpoints.len();
        let shared = Arc::new(Shared {
            pid: std::process::id(),
            send_buffers,
            receive_window_bytes,
            context: Default::default(),
            backend,
            endpoints,
            limit,
            // One group can carry one RPC per peer. Limiting group jobs to the
            // old per-peer queue cap preserves the aggregate RPC bound too.
            queue_capacity,
            timeout,
            state: Mutex::new(State {
                jobs: VecDeque::new(),
                workers: vec![],
                live: 0,
                busy: 0,
                closed: false,
                preparation: Preparation::New,
            }),
            jobs_ready: Condvar::new(),
            available: Condvar::new(),
        });
        let lifetime = Arc::new(PoolLifetime(Arc::clone(&shared)));
        Ok((0..count)
            .map(|endpoint| Self {
                shared: Arc::clone(&shared),
                _lifetime: Arc::clone(&lifetime),
                endpoint,
            })
            .collect())
    }

    /// Prepare every planned owner before admitting business traffic. This is
    /// explicit: idle UCX owners consume peer session capacity as well as CPU.
    /// Concurrent callers share one preparation, and failure closes the pool.
    pub fn prepare_connections(&self) -> Result<usize> {
        if self.shared.pid != std::process::id() {
            return Err("client cannot be used after fork; create a new client".into());
        }
        let shared = &self.shared;
        let mut state = shared.state.lock().map_err(|e| e.to_string())?;
        if state.closed {
            return Err("client closed".into());
        }
        if matches!(state.preparation, Preparation::New) {
            if state.live != 0 {
                return Err("prepare connections before the first request".into());
            }
            let deadline = Instant::now() + shared.timeout;
            state.preparation = Preparation::Connecting {
                remaining: shared.limit,
                deadline,
            };
            for _ in 0..shared.limit {
                if let Err(error) = start_worker(shared, &mut state, Some(deadline)) {
                    state.preparation = Preparation::Failed(error);
                    shared.jobs_ready.notify_all();
                    shared.available.notify_all();
                    break;
                }
            }
        }
        let result = loop {
            if state.closed {
                break Err("client closed during connection preparation".into());
            }
            match &state.preparation {
                Preparation::Ready => break Ok(shared.limit),
                Preparation::Failed(error) => break Err(error.clone()),
                Preparation::Connecting { deadline, .. } => {
                    let remaining = deadline.saturating_duration_since(Instant::now());
                    if remaining.is_zero() {
                        state.preparation =
                            Preparation::Failed("connection preparation timeout".into());
                        shared.jobs_ready.notify_all();
                        shared.available.notify_all();
                        continue;
                    }
                    state = shared.available.wait_timeout(state, remaining).unwrap().0;
                }
                Preparation::New => unreachable!(),
            }
        };
        drop(state);
        if result.is_err() {
            // A native connect cannot always be interrupted. Drain it on its
            // owner before returning; the timeout never permits detached work.
            self.close();
        }
        result
    }

    pub fn payload_buffer(&self, length: usize) -> Vec<u8> {
        self.shared.send_buffers.as_ref().map_or_else(
            || Vec::with_capacity(length),
            |buffers| buffers.take(length),
        )
    }

    pub fn copy_packet(&self, packet: &[&[u8]]) -> Packet {
        packet
            .iter()
            .enumerate()
            .map(|(index, frame)| {
                if index == 0 {
                    return frame.to_vec();
                }
                let mut bytes = self.payload_buffer(frame.len());
                bytes.extend_from_slice(frame);
                bytes
            })
            .collect()
    }

    pub fn call(&self, packet: impl IntoIterator<Item = impl Into<Frame>>) -> Result<Packet> {
        self.submit(packet)?.wait()
    }

    pub fn submit(
        &self,
        packet: impl IntoIterator<Item = impl Into<Frame>>,
    ) -> Result<PendingReply> {
        let packet = packet.into_iter().map(Into::into).collect::<Vec<_>>();
        protocol::validate_packet(&packet)?;
        self.submit_job(Work::Single {
            endpoint: self.endpoint,
            packet,
            output: None,
        })
    }

    pub fn submit_into(
        &self,
        packet: Vec<Frame>,
        grant: WriteGrant,
        copies: Arc<CopyExecutor>,
        completion: Option<Arc<CompletionSignal>>,
    ) -> Result<PendingWrite> {
        protocol::validate_packet(&packet)?;
        self.submit_job_notified(
            Work::Single {
                endpoint: self.endpoint,
                packet,
                output: Some(OutputJob { grant, copies }),
            },
            completion,
        )
        .map(PendingWrite)
    }

    pub(crate) fn submit_group(
        &self,
        requests: Vec<OutputRequest>,
        copies: Arc<CopyExecutor>,
        completion: Option<Arc<CompletionSignal>>,
    ) -> Result<PendingWrite> {
        if self.shared.backend != "ucx-rma" || requests.is_empty() {
            return Err("invalid grouped output submission".into());
        }
        for request in &requests {
            if request.endpoint >= self.shared.endpoints.len() {
                return Err("grouped output requires valid peers".into());
            }
            protocol::validate_packet(&request.packet)?;
        }
        self.submit_job_notified(Work::Group(requests, copies), completion)
            .map(PendingWrite)
    }

    fn submit_job(&self, request: Work) -> Result<PendingReply> {
        self.submit_job_notified(request, None)
    }

    fn submit_job_notified(
        &self,
        request: Work,
        completion: Option<Arc<CompletionSignal>>,
    ) -> Result<PendingReply> {
        if self.shared.pid != std::process::id() {
            return Err("client cannot be used after fork; create a new client".into());
        }
        let shared = &self.shared;
        let deadline = Instant::now() + shared.timeout;
        let admission = crate::trace::Span::new("client.admission_wait", 0);
        let mut state = shared.state.lock().map_err(|e| e.to_string())?;
        loop {
            if state.closed {
                return Err("client closed".into());
            }
            if matches!(
                state.preparation,
                Preparation::Connecting { .. } | Preparation::Failed(_)
            ) {
                return Err("client connections are not ready".into());
            }
            if state.jobs.len() < shared.queue_capacity {
                break;
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err("connection pool timeout".into());
            }
            state = shared
                .available
                .wait_timeout(state, remaining)
                .map_err(|e| e.to_string())?
                .0;
        }
        // Start only enough owners for queued/running work; no thread or UCX
        // context is created just because a client has a large configured cap.
        if state.live < shared.limit && state.jobs.len() >= state.live - state.busy {
            start_worker(shared, &mut state, None)?;
        }
        let (sender, receiver) = mpsc::channel();
        state.jobs.push_back(Job {
            request,
            context: crate::trace::context(),
            submitted: if crate::trace::enabled() {
                crate::trace::now()
            } else {
                0
            },
            deadline,
            result: ReplySender {
                sender: Some(sender),
                completion,
            },
        });
        shared.jobs_ready.notify_one();
        drop(state);
        admission.finish(0);
        Ok(PendingReply::new(receiver))
    }

    pub fn close(&self) {
        close_shared(&self.shared);
    }
}

fn close_shared(shared: &Shared) {
    if shared.pid != std::process::id() {
        // Inherited workers do not exist in the child; never touch their
        // locks or native handles. Their inherited Arc references pin them.
        return;
    }
    let mut state = shared.state.lock().unwrap();
    state.closed = true;
    let queued = std::mem::take(&mut state.jobs);
    shared.jobs_ready.notify_all();
    shared.available.notify_all();
    drop(state);
    for job in queued {
        // Revoke queued output authority before acknowledging cancellation.
        drop(job.request);
        job.result.send(Err("client closed".to_string().into()));
    }
    // Every close caller waits for active calls and connection teardown.
    // Python invokes explicit close without the GIL so callbacks can finish.
    let mut state = shared.state.lock().unwrap();
    while state.live != 0 {
        state = shared.available.wait(state).unwrap();
    }
    let workers = std::mem::take(&mut state.workers);
    drop(state);
    for worker in workers {
        let _ = worker.join();
    }
    shared.context.close();
}

fn start_worker(shared: &Arc<Shared>, state: &mut State, prepare: Option<Instant>) -> Result<()> {
    let owner = Arc::clone(shared);
    let worker = thread::Builder::new()
        .name("tq-rpc".into())
        .spawn(move || worker(owner, prepare))
        .map_err(|e| format!("RPC worker creation failed: {e}"))?;
    state.live += 1;
    state.workers.push(worker);
    Ok(())
}

fn connect_ready(shared: &Shared, deadline: Instant) -> Result<RpcOwner> {
    let remaining = deadline.saturating_duration_since(Instant::now());
    if remaining.is_zero() {
        return Err("connection preparation timeout".into());
    }
    // Keep the configured RPC timeout on the persistent connection. The shared
    // preparation deadline decides readiness; close still drains native work.
    let mut connection = RpcOwner::connect(
        &shared.backend,
        &shared.endpoints,
        shared.timeout,
        shared.receive_window_bytes,
        &shared.context,
    )?;
    if Instant::now() >= deadline {
        return Err("connection preparation timeout".into());
    }
    // A local socket/endpoint alone is not readiness. Each owner completes its
    // own read-only ping, covering peer progress and protocol compatibility.
    let header = rmp_serde::to_vec_named(&protocol::map([
        ("version".into(), protocol::VERSION.into()),
        ("op".into(), "ping".into()),
        ("prepare_transport".into(), true.into()),
    ]))
    .map_err(|e| e.to_string())?;
    for endpoint in 0..shared.endpoints.len() {
        let reply = connection.call(endpoint, vec![header.clone().into()], None)?;
        if Instant::now() >= deadline {
            return Err("connection preparation timeout".into());
        }
        if reply.len() != 1 {
            return Err("invalid readiness response framing".into());
        }
        let response: protocol::Response =
            rmp_serde::from_slice(&reply[0]).map_err(|e| e.to_string())?;
        if let Some(error) = response.error {
            return Err(format!("readiness ping failed: {error}"));
        }
        if response.data.as_u64() != Some(u64::from(protocol::VERSION)) {
            return Err("incompatible readiness response version".into());
        }
    }
    connection.prepare_receive(deadline)?;
    if Instant::now() >= deadline {
        return Err("connection preparation timeout".into());
    }
    Ok(connection)
}

fn worker(shared: Arc<Shared>, prepare: Option<Instant>) {
    let mut connection = prepare.and_then(|deadline| {
        let span = crate::trace::Span::new("client.prepare_owner", 0);
        let result = catch_unwind(AssertUnwindSafe(|| connect_ready(&shared, deadline)))
            .unwrap_or_else(|_| Err("RPC owner preparation panicked".into()));
        span.finish(i32::from(result.is_err()));
        let mut state = shared.state.lock().unwrap();
        if let Preparation::Connecting { remaining, .. } = &mut state.preparation {
            match &result {
                Ok(_) => {
                    *remaining -= 1;
                    if *remaining == 0 {
                        state.preparation = Preparation::Ready;
                    }
                }
                Err(error) => state.preparation = Preparation::Failed(error.clone()),
            }
        }
        shared.jobs_ready.notify_all();
        shared.available.notify_all();
        result.ok()
    });
    loop {
        let mut state = shared.state.lock().unwrap();
        while !state.closed
            && !matches!(state.preparation, Preparation::Failed(_))
            && state.jobs.is_empty()
        {
            state = shared.jobs_ready.wait(state).unwrap();
        }
        if state.closed || matches!(state.preparation, Preparation::Failed(_)) {
            break;
        }
        let job = state.jobs.pop_front().unwrap();
        state.busy += 1;
        shared.available.notify_all();
        drop(state);
        let context = crate::trace::enter(job.context);
        if job.submitted != 0 {
            crate::trace::record(
                "client.queue_wait",
                job.submitted,
                crate::trace::now().saturating_sub(job.submitted),
                0,
                0,
                [0; 4],
            );
        }
        let bytes = match &job.request {
            Work::Single { packet, .. } => packet.iter().skip(1).map(|b| b.len() as u64).sum(),
            Work::Group(..) => 0,
        };
        let rpc = crate::trace::Span::new("client.rpc", bytes);
        let expired = Instant::now() >= job.deadline;
        let result = catch_unwind(AssertUnwindSafe(|| {
            if expired {
                drop(job.request);
                return Err("connection pool timeout".to_string().into());
            }
            if connection.is_none() {
                let span = crate::trace::Span::new("client.connect", 0);
                let connected = RpcOwner::connect(
                    &shared.backend,
                    &shared.endpoints,
                    shared.timeout,
                    shared.receive_window_bytes,
                    &shared.context,
                );
                span.finish(i32::from(connected.is_err()));
                connection = Some(connected?);
            }
            let connection = connection.as_mut().unwrap();
            match job.request {
                Work::Group(requests, copies) => connection
                    .call_group(requests, shared.send_buffers.as_ref(), &copies)
                    .map(|()| Reply::Written),
                Work::Single {
                    endpoint,
                    packet,
                    output: Some(output),
                } => connection
                    .call_into(
                        OutputRequest {
                            endpoint,
                            packet,
                            grant: output.grant,
                            context: crate::trace::context(),
                            read_bytes: None,
                        },
                        shared.send_buffers.as_ref(),
                        &output.copies,
                    )
                    .map(|()| Reply::Written),
                Work::Single {
                    endpoint,
                    packet,
                    output: None,
                } => connection
                    .call(endpoint, packet, shared.send_buffers.as_deref())
                    .map(Reply::Frames)
                    .map_err(ReadError::from),
            }
        }))
        .unwrap_or_else(|_| Err("RPC worker panicked".to_string().into()));
        if result.is_err() && !expired {
            // A failed exchange must never reuse its framing state. No retry:
            // PUT may already have published before its response was lost.
            connection = None;
        }
        rpc.finish(i32::from(result.is_err()));
        drop(context);
        let mut state = shared.state.lock().unwrap();
        state.busy -= 1;
        shared.available.notify_all();
        drop(state);
        job.result.send(result);
    }
    // Drop the native connection on its owner before advertising full shutdown.
    drop(connection);
    let mut state = shared.state.lock().unwrap();
    state.live -= 1;
    shared.available.notify_all();
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    #[test]
    fn completion_signal_cannot_lose_send_between_scan_and_sleep() {
        let signal = Arc::new(CompletionSignal::default());
        let (tx, rx) = mpsc::channel();
        let sender = ReplySender {
            sender: Some(tx),
            completion: Some(Arc::clone(&signal)),
        };
        let mut ticket = PendingWrite(PendingReply::new(rx));
        let (scan_tx, scan_rx) = mpsc::channel();
        let (sent_tx, sent_rx) = mpsc::channel();
        let producer = thread::spawn(move || {
            scan_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            // Place the result in the exact scan-to-wait gap. Drop must notify
            // after publication, and cannot take the waiter mutex until wait
            // atomically releases it. No timing sleeps or polling are involved.
            sender
                .sender
                .as_ref()
                .unwrap()
                .send(Ok(Reply::Written))
                .ok()
                .unwrap();
            sent_tx.send(()).unwrap();
            drop(sender);
        });
        let mut first = true;
        signal
            .wait(|| {
                if first {
                    first = false;
                    assert!(!ticket.probe_ready());
                    scan_tx.send(()).unwrap();
                    sent_rx.recv_timeout(Duration::from_secs(5)).unwrap();
                    None
                } else {
                    ticket.probe_ready().then_some(())
                }
            })
            .unwrap();
        ticket.wait().unwrap();
        producer.join().unwrap();
    }

    #[test]
    fn completion_signal_wakes_for_disconnection_and_explicit_failure() {
        for disconnected in [true, false] {
            let signal = Arc::new(CompletionSignal::default());
            let (tx, rx) = mpsc::channel();
            let sender = ReplySender {
                sender: Some(tx),
                completion: Some(Arc::clone(&signal)),
            };
            let mut ticket = PendingWrite(PendingReply::new(rx));
            let producer = thread::spawn(move || {
                if disconnected {
                    drop(sender);
                } else {
                    sender.send(Err("injected cancellation".to_string().into()));
                }
            });
            signal.wait(|| ticket.probe_ready().then_some(())).unwrap();
            assert!(ticket.wait().is_err());
            producer.join().unwrap();
        }
    }

    struct Peer {
        endpoint: String,
        stop: Arc<AtomicBool>,
        thread: Option<JoinHandle<()>>,
    }

    impl Peer {
        fn new(mut respond: impl FnMut(Packet) -> Packet + Send + 'static) -> Self {
            let stop = Arc::new(AtomicBool::new(false));
            let stopping = Arc::clone(&stop);
            let (ready, address) = mpsc::channel();
            let thread = thread::spawn(move || {
                let ctx = zmq::Context::new();
                let socket = ctx.socket(zmq::REP).unwrap();
                socket.set_linger(0).unwrap();
                socket.set_rcvtimeo(50).unwrap();
                socket.set_sndtimeo(500).unwrap();
                socket.bind("tcp://127.0.0.1:*").unwrap();
                ready
                    .send(socket.get_last_endpoint().unwrap().unwrap())
                    .unwrap();
                while !stopping.load(Ordering::Acquire) {
                    match socket.recv_multipart(0) {
                        Ok(packet) => {
                            socket.send_multipart(respond(packet), 0).unwrap();
                        }
                        Err(zmq::Error::EAGAIN) => continue,
                        Err(error) => panic!("test peer: {error}"),
                    }
                }
            });
            Self {
                endpoint: address.recv_timeout(Duration::from_secs(5)).unwrap(),
                stop,
                thread: Some(thread),
            }
        }

        fn client(&self, timeout: Duration, queue: usize) -> Client {
            Client::new(
                "zmq".into(),
                self.endpoint.clone(),
                1,
                timeout,
                queue,
                None,
                0,
            )
            .unwrap()
        }
    }

    impl Drop for Peer {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::Release);
            self.thread.take().unwrap().join().unwrap();
        }
    }

    fn packet() -> Packet {
        vec![b"test".to_vec()]
    }

    #[test]
    fn last_facade_joins_pool_but_earlier_drop_keeps_siblings_usable() {
        let peer = Peer::new(|packet| packet);
        let client = peer.client(deadline(), 1);
        let sibling = Client {
            shared: Arc::clone(&client.shared),
            _lifetime: Arc::clone(&client._lifetime),
            endpoint: 0,
        };
        assert_eq!(client.call(packet()).unwrap(), packet());
        let shared = Arc::clone(&client.shared);
        drop(client);
        assert!(!shared.state.lock().unwrap().closed);
        assert_eq!(sibling.call(packet()).unwrap(), packet());
        drop(sibling);
        let state = shared.state.lock().unwrap();
        assert!(state.closed && state.live == 0 && state.workers.is_empty());
    }
    fn deadline() -> Duration {
        Duration::from_secs(3)
    }

    fn pong() -> Packet {
        protocol::reply(
            protocol::Response {
                data: protocol::VERSION.into(),
                ..Default::default()
            },
            vec![],
        )
    }

    fn output() -> Arc<crate::output::BatchOutput> {
        Arc::new(
            crate::output::BatchOutput::new(
                vec!["key".into()],
                vec![protocol::Field {
                    name: "x".into(),
                    kind: "tensor".into(),
                    dtype: "uint8".into(),
                    shapes: vec![vec![4]].into(),
                    sizes: vec![4].into(),
                }],
                vec![(0, 1)],
            )
            .unwrap(),
        )
    }

    fn output_reply() -> Packet {
        protocol::reply(
            protocol::Response {
                keys: vec!["key".into()],
                fields: vec![protocol::Field {
                    name: "x".into(),
                    kind: "tensor".into(),
                    dtype: "uint8".into(),
                    shapes: vec![vec![4]].into(),
                    sizes: vec![4].into(),
                }],
                ..Default::default()
            },
            vec![vec![3, 1, 4, 2]],
        )
    }

    fn submit_output(client: &Client, out: &Arc<crate::output::BatchOutput>) -> PendingWrite {
        client
            .submit_into(
                packet().into_iter().map(Into::into).collect(),
                out.begin(0, &["key".into()]).unwrap(),
                Arc::new(CopyExecutor::new(1).unwrap()),
                None,
            )
            .unwrap()
    }

    #[test]
    fn targeted_ticket_drop_drains_writes_before_returning() {
        let (started, seen) = mpsc::channel();
        let (release, gate) = mpsc::channel();
        let peer = Peer::new(move |_| {
            started.send(()).unwrap();
            gate.recv_timeout(deadline()).unwrap();
            output_reply()
        });
        let client = peer.client(deadline(), 1);
        let out = output();
        let ticket = submit_output(&client, &out);
        seen.recv_timeout(deadline()).unwrap();
        assert!(out.finish().is_err());
        let (done, drained) = mpsc::channel();
        let dropping = thread::spawn(move || {
            drop(ticket);
            done.send(()).unwrap();
        });
        assert!(drained.recv_timeout(Duration::from_millis(20)).is_err());
        release.send(()).unwrap();
        drained.recv_timeout(deadline()).unwrap();
        dropping.join().unwrap();
        assert_eq!(out.finish().unwrap(), vec![vec![3, 1, 4, 2]]);
    }

    #[test]
    fn output_queue_expiry_and_close_revoke_authority_before_reply() {
        for close in [false, true] {
            let (started, seen) = mpsc::channel();
            let (release, gate) = mpsc::channel();
            let calls = Arc::new(AtomicUsize::new(0));
            let observed = Arc::clone(&calls);
            let peer = Peer::new(move |p| {
                observed.fetch_add(1, Ordering::Relaxed);
                started.send(()).unwrap();
                gate.recv_timeout(deadline()).unwrap();
                p
            });
            let client = Arc::new(peer.client(deadline(), 1));
            let running = client.submit(packet()).unwrap();
            seen.recv_timeout(deadline()).unwrap();
            let out = output();
            let queued = submit_output(&client, &out);
            let closer = if close {
                let client = Arc::clone(&client);
                Some(thread::spawn(move || client.close()))
            } else {
                client
                    .shared
                    .state
                    .lock()
                    .unwrap()
                    .jobs
                    .front_mut()
                    .unwrap()
                    .deadline = Instant::now();
                release.send(()).unwrap();
                None
            };
            assert!(matches!(queued.wait(), Err(ReadError::Invalid(_))));
            assert!(out.finish().is_err());
            assert!(out.begin(0, &["key".into()]).is_err());
            if close {
                release.send(()).unwrap();
            }
            running.wait().unwrap();
            if let Some(closer) = closer {
                closer.join().unwrap();
            }
            assert_eq!(calls.load(Ordering::Relaxed), 1);
        }
    }

    #[test]
    fn output_errors_preserve_type_and_never_replay_failed_calls() {
        let calls = Arc::new(AtomicUsize::new(0));
        let seen = Arc::clone(&calls);
        let peer = Peer::new(move |_| match seen.fetch_add(1, Ordering::Relaxed) {
            0 => protocol::error("missing key"),
            1 => vec![b"malformed".to_vec()],
            _ => output_reply(),
        });
        let client = peer.client(deadline(), 1);
        for response_error in [true, false] {
            let out = output();
            let error = submit_output(&client, &out).wait().unwrap_err();
            assert_eq!(matches!(error, ReadError::Response(_)), response_error);
            assert!(out.finish().is_err());
        }
        let out = output();
        submit_output(&client, &out).wait().unwrap();
        assert_eq!(out.finish().unwrap(), vec![vec![3, 1, 4, 2]]);
        assert_eq!(calls.load(Ordering::Relaxed), 3);
        assert_eq!(client.shared.state.lock().unwrap().workers.len(), 1);
    }

    #[test]
    fn prepared_owners_each_ping_and_are_reused_without_expansion() {
        let pings = Arc::new(AtomicUsize::new(0));
        let seen = pings.clone();
        let peer = Peer::new(move |p| {
            if p == packet() {
                return p;
            }
            seen.fetch_add(1, Ordering::Relaxed);
            pong()
        });
        let client = Client::new(
            "zmq".into(),
            peer.endpoint.clone(),
            4,
            deadline(),
            32,
            None,
            0,
        )
        .unwrap();
        assert_eq!(client.prepare_connections().unwrap(), 4);
        assert_eq!(client.prepare_connections().unwrap(), 4);
        for _ in 0..3 {
            let tickets: Vec<_> = (0..32).map(|_| client.submit(packet()).unwrap()).collect();
            for ticket in tickets {
                assert_eq!(ticket.wait().unwrap(), packet());
            }
            let state = client.shared.state.lock().unwrap();
            assert_eq!(state.live, 4);
            assert_eq!(state.workers.len(), 4);
        }
        assert_eq!(pings.load(Ordering::Relaxed), 4);
        client.close();
        assert_eq!(client.shared.state.lock().unwrap().live, 0);
        assert!(client.prepare_connections().unwrap_err().contains("closed"));
    }

    #[test]
    fn contended_producers_and_idle_owners_make_progress_with_a_small_queue() {
        let peer = Peer::new(|p| if p[0] == b"job" { p } else { pong() });
        let client = Arc::new(
            Client::new(
                "zmq".into(),
                peer.endpoint.clone(),
                4,
                deadline(),
                2,
                None,
                0,
            )
            .unwrap(),
        );
        assert_eq!(client.prepare_connections().unwrap(), 4);
        std::thread::scope(|scope| {
            for producer in 0..12u8 {
                let client = &client;
                scope.spawn(move || {
                    for sequence in 0..16u8 {
                        let request = vec![b"job".to_vec(), vec![producer, sequence]];
                        let reply = client.call(request.clone()).unwrap();
                        assert_eq!(reply, request);
                    }
                });
            }
        });
        client.close();
        let state = client.shared.state.lock().unwrap();
        assert!(state.closed && state.live == 0 && state.jobs.is_empty());
    }

    #[test]
    fn readiness_failure_drains_successful_and_failed_owners() {
        let pings = Arc::new(AtomicUsize::new(0));
        let seen = pings.clone();
        let peer = Peer::new(move |_| {
            if seen.fetch_add(1, Ordering::Relaxed) == 0 {
                pong()
            } else {
                protocol::error("not ready")
            }
        });
        let client = Client::new(
            "zmq".into(),
            peer.endpoint.clone(),
            3,
            deadline(),
            4,
            None,
            0,
        )
        .unwrap();
        assert!(
            client
                .prepare_connections()
                .unwrap_err()
                .contains("not ready")
        );
        let state = client.shared.state.lock().unwrap();
        assert_eq!(state.live, 0);
        assert!(state.workers.is_empty());
        assert!(state.closed);
    }

    #[test]
    fn concurrent_preparation_is_shared_and_does_not_admit_requests() {
        let (started, seen) = mpsc::channel();
        let (release, gate) = mpsc::channel();
        let calls = Arc::new(AtomicUsize::new(0));
        let observed = calls.clone();
        let peer = Peer::new(move |_| {
            if observed.fetch_add(1, Ordering::Relaxed) == 0 {
                started.send(()).unwrap();
                gate.recv_timeout(deadline()).unwrap();
            }
            pong()
        });
        let client = Arc::new(
            Client::new(
                "zmq".into(),
                peer.endpoint.clone(),
                4,
                deadline(),
                4,
                None,
                0,
            )
            .unwrap(),
        );
        let prepare = |client: Arc<Client>| thread::spawn(move || client.prepare_connections());
        let first = prepare(client.clone());
        seen.recv_timeout(deadline()).unwrap();
        let second = prepare(client.clone());
        assert!(client.submit(packet()).err().unwrap().contains("not ready"));
        release.send(()).unwrap();
        assert_eq!(first.join().unwrap().unwrap(), 4);
        assert_eq!(second.join().unwrap().unwrap(), 4);
        assert_eq!(calls.load(Ordering::Relaxed), 4);
    }

    #[test]
    fn close_during_preparation_waits_for_owners_and_returns_no_ready_client() {
        let (started, seen) = mpsc::channel();
        let (release, gate) = mpsc::channel();
        let peer = Peer::new(move |_| {
            started.send(()).unwrap();
            gate.recv_timeout(deadline()).unwrap();
            pong()
        });
        let client = Arc::new(peer.client(deadline(), 1));
        let preparing = client.clone();
        let preparer = thread::spawn(move || preparing.prepare_connections());
        seen.recv_timeout(deadline()).unwrap();
        let shutdown = client.clone();
        let closer = thread::spawn(move || shutdown.close());
        {
            let shared = &client.shared;
            let state = shared.state.lock().unwrap();
            let (state, timed) = shared
                .available
                .wait_timeout_while(state, deadline(), |s| !s.closed)
                .unwrap();
            assert!(!timed.timed_out());
            assert_eq!(state.live, 1);
        }
        release.send(()).unwrap();
        assert!(preparer.join().unwrap().unwrap_err().contains("closed"));
        closer.join().unwrap();
        assert_eq!(client.shared.state.lock().unwrap().live, 0);
    }

    #[test]
    fn prepare_after_lazy_use_is_rejected_without_losing_the_connection() {
        let peer = Peer::new(|p| p);
        let client = peer.client(deadline(), 1);
        client.call(packet()).unwrap();
        assert!(
            client
                .prepare_connections()
                .unwrap_err()
                .contains("before the first request")
        );
        assert_eq!(client.call(packet()).unwrap(), packet());
    }

    #[test]
    fn unavailable_peer_times_out_and_releases_all_owners() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = format!("tcp://{}", listener.local_addr().unwrap());
        // The socket accepts TCP but never speaks ZMQ. A locally connected
        // socket must not be accepted as application readiness.
        let client = Client::new(
            "zmq".into(),
            endpoint,
            2,
            Duration::from_millis(50),
            2,
            None,
            0,
        )
        .unwrap();
        assert!(client.prepare_connections().is_err());
        let state = client.shared.state.lock().unwrap();
        assert_eq!(state.live, 0);
        assert!(state.workers.is_empty());
        assert!(state.closed);
    }

    #[test]
    fn owner_is_lazy_reused_and_released() {
        let peer = Peer::new(|p| p);
        let client = peer.client(deadline(), 2);
        let weak = Arc::downgrade(&client.shared);
        assert_eq!(client.shared.state.lock().unwrap().live, 0);
        let mut owner = None;
        for _ in 0..32 {
            assert_eq!(client.call(packet()).unwrap(), packet());
            let state = client.shared.state.lock().unwrap();
            assert_eq!(state.live, 1);
            assert_eq!(state.workers.len(), 1);
            let id = state.workers[0].thread().id();
            assert_eq!(*owner.get_or_insert(id), id);
            assert_ne!(id, thread::current().id());
        }
        client.close();
        assert!(client.call(packet()).unwrap_err().contains("closed"));
        assert_eq!(client.shared.state.lock().unwrap().live, 0);
        drop(client);
        assert!(weak.upgrade().is_none());
    }

    #[test]
    fn expired_queue_entry_is_never_sent_or_retried() {
        let (started, seen) = mpsc::channel();
        let (release, gate) = mpsc::channel();
        let peer = Peer::new(move |p| {
            started.send(()).unwrap();
            gate.recv_timeout(deadline()).unwrap();
            p
        });
        let client = peer.client(Duration::from_millis(500), 1);
        let first = client.submit(packet()).unwrap();
        seen.recv_timeout(deadline()).unwrap();
        let queued = client.submit(packet()).unwrap();
        // Expire only the queued request, without waiting for a transport timeout.
        client
            .shared
            .state
            .lock()
            .unwrap()
            .jobs
            .front_mut()
            .unwrap()
            .deadline = Instant::now();
        release.send(()).unwrap();
        first.wait().unwrap();
        assert!(queued.wait().unwrap_err().contains("timeout"));
        let third = client.submit(packet()).unwrap();
        seen.recv_timeout(deadline()).unwrap();
        release.send(()).unwrap();
        third.wait().unwrap();
        assert!(seen.try_recv().is_err());
        assert_eq!(client.shared.state.lock().unwrap().workers.len(), 1);
    }

    #[test]
    fn close_wakes_admission_cancels_queue_and_drains_active_work() {
        let (started, seen) = mpsc::channel();
        let (release, gate) = mpsc::channel();
        let peer = Peer::new(move |p| {
            started.send(()).unwrap();
            gate.recv_timeout(deadline()).unwrap();
            p
        });
        let client = Arc::new(peer.client(deadline(), 1));
        let first = client.submit(packet()).unwrap();
        seen.recv_timeout(deadline()).unwrap();
        let queued = client.submit(packet()).unwrap();
        let (admitted, admission) = mpsc::channel();
        let submitting = Arc::clone(&client);
        let waiter = thread::spawn(move || {
            admitted.send(submitting.submit(packet()).err()).unwrap();
        });
        assert!(admission.recv_timeout(Duration::from_millis(20)).is_err());
        let (closed, closing) = mpsc::channel();
        let shutdown = Arc::clone(&client);
        let closer = thread::spawn(move || {
            shutdown.close();
            closed.send(()).unwrap();
        });
        assert!(queued.wait().unwrap_err().contains("closed"));
        assert!(
            admission
                .recv_timeout(deadline())
                .unwrap()
                .unwrap()
                .contains("closed")
        );
        assert!(closing.recv_timeout(Duration::from_millis(20)).is_err());
        release.send(()).unwrap();
        first.wait().unwrap();
        closing.recv_timeout(deadline()).unwrap();
        waiter.join().unwrap();
        closer.join().unwrap();
        assert!(seen.try_recv().is_err());
    }

    #[test]
    fn abandoned_ticket_waits_for_active_transport() {
        let (started, seen) = mpsc::channel();
        let (release, gate) = mpsc::channel();
        let peer = Peer::new(move |p| {
            started.send(()).unwrap();
            gate.recv_timeout(deadline()).unwrap();
            p
        });
        let client = peer.client(deadline(), 1);
        let ticket = client.submit(packet()).unwrap();
        seen.recv_timeout(deadline()).unwrap();
        let (done, drained) = mpsc::channel();
        let dropping = thread::spawn(move || {
            drop(ticket);
            done.send(()).unwrap();
        });
        assert!(drained.recv_timeout(Duration::from_millis(20)).is_err());
        release.send(()).unwrap();
        drained.recv_timeout(deadline()).unwrap();
        dropping.join().unwrap();
    }

    #[test]
    fn framing_failure_reconnects_without_replaying_or_replacing_owner() {
        let calls = Arc::new(AtomicUsize::new(0));
        let observed = Arc::clone(&calls);
        let peer = Peer::new(move |p| {
            if observed.fetch_add(1, Ordering::Relaxed) == 0 {
                vec![vec![1]; protocol::MAX_FRAMES + 1]
            } else {
                p
            }
        });
        let client = peer.client(deadline(), 1);
        assert!(client.call(packet()).is_err());
        assert_eq!(client.call(packet()).unwrap(), packet());
        assert_eq!(calls.load(Ordering::Relaxed), 2);
        assert_eq!(client.shared.state.lock().unwrap().workers.len(), 1);
    }
}

#[cfg(test)]
mod readiness_probe_tests {
    use super::*;

    #[test]
    fn completion_probe_retains_success_errors_and_disconnect_until_consumed() {
        for mode in 0..3 {
            let (sender, receiver) = mpsc::channel();
            let mut reply = PendingReply::new(receiver);
            assert!(!reply.probe_ready());
            match mode {
                0 => sender
                    .send(Ok(Reply::Frames(vec![Frame::Owned(vec![1, 2, 3])])))
                    .unwrap(),
                1 => sender
                    .send(Err("injected response failure".to_string().into()))
                    .unwrap(),
                _ => (),
            }
            drop(sender);
            assert!(reply.probe_ready());
            assert!(reply.probe_ready());
            let result = reply.wait();
            if mode == 0 {
                assert_eq!(result.unwrap(), vec![vec![1, 2, 3]]);
            } else {
                assert!(result.is_err());
            }
        }
    }
}
