// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

//! Opt-in bounded diagnostics. Event delivery never waits for disk or changes RPC results.
use serde::{Deserialize, Serialize};
use std::{
    cell::Cell,
    fs::{self, File, OpenOptions},
    io::{BufWriter, Read, Write},
    marker::PhantomData,
    path::PathBuf,
    rc::Rc,
    sync::{
        Arc, OnceLock,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
        mpsc::{self, SyncSender},
    },
    time::{Duration, SystemTime, UNIX_EPOCH},
};

/// origin[2], API, chunk, RPC, SU, local connection, local exchange.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct Context(pub [u64; 8]);

thread_local! {
    static CONTEXT: Cell<Context> = const { Cell::new(Context([0; 8])) };
    static THREAD: u64 = IDS.fetch_add(1, Ordering::Relaxed);
    #[cfg(target_os="linux")]
    static NATIVE_THREAD: u64 = unsafe { libc::syscall(libc::SYS_gettid) as u64 };
}
static IDS: AtomicU64 = AtomicU64::new(1);
static SINK: OnceLock<std::result::Result<Option<Sink>, String>> = OnceLock::new();

#[derive(Serialize)]
struct Event {
    t: u64,
    d: u64,
    thread: u64,
    tid: Option<u64>,
    n: &'static str,
    c: Context,
    b: u64,
    s: i32,
    v: [u64; 4],
    #[serde(skip_serializing_if = "Option::is_none")]
    cpu_ns: Option<u64>,
}

// Small metadata batches; this is unrelated to payload or network message size.
const EVENTS_PER_BATCH: usize = 64;

struct BatchCredit {
    available: Arc<AtomicUsize>,
    bytes: usize,
}
impl BatchCredit {
    fn acquire(available: &Arc<AtomicUsize>, bytes: usize) -> Option<Self> {
        let mut current = available.load(Ordering::Relaxed);
        loop {
            let next = current.checked_sub(bytes)?;
            match available.compare_exchange_weak(
                current,
                next,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => {
                    return Some(Self {
                        available: Arc::clone(available),
                        bytes,
                    });
                }
                Err(observed) => current = observed,
            }
        }
    }
}
impl Drop for BatchCredit {
    fn drop(&mut self) {
        self.available.fetch_add(self.bytes, Ordering::Relaxed);
    }
}
struct EventBatch {
    // Field drop order frees the allocation before returning its byte credit.
    events: Vec<Event>,
    _credit: BatchCredit,
}

enum Command {
    Event(Event),
    Batch(EventBatch),
    Flush(mpsc::Sender<std::result::Result<(), String>>),
}

// Limit queued command storage independently from the on-disk trace budget.
// Channel bookkeeping and the writer's serialization buffer are additional.
fn queue_budget(value: Option<&str>) -> std::result::Result<(usize, usize), String> {
    let bytes = match value {
        Some(value) => value
            .parse::<usize>()
            .map_err(|_| "invalid TQ_TRACE_QUEUE_BYTES")?,
        None => 16 * 1024 * 1024,
    };
    if !(64 * 1024..=64 * 1024 * 1024).contains(&bytes) {
        return Err("TQ_TRACE_QUEUE_BYTES must be 65536..67108864".into());
    }
    Ok((bytes, bytes / std::mem::size_of::<Command>()))
}

struct Sink {
    sender: SyncSender<Command>,
    dropped: Arc<AtomicU64>,
    batch_available: Arc<AtomicUsize>,
    origin: [u64; 2],
    pid: u32,
    path: PathBuf,
    recording: AtomicBool,
}

pub fn now() -> u64 {
    let mut value = std::mem::MaybeUninit::<libc::timespec>::uninit();
    // CLOCK_MONOTONIC is the same clock used by Python and the UCX shim on this host.
    if unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, value.as_mut_ptr()) } != 0 {
        return 0; // The importer rejects a zero timestamp; diagnostics never panic an RPC.
    }
    let value = unsafe { value.assume_init() };
    value.tv_sec as u64 * 1_000_000_000 + value.tv_nsec as u64
}

fn initialize() -> std::result::Result<Option<Sink>, String> {
    let Some(directory) = std::env::var_os("TQ_TRACE_DIR") else {
        return Ok(None);
    };
    let directory = PathBuf::from(directory);
    let configured = std::env::var("TQ_TRACE_QUEUE_BYTES")
        .map(Some)
        .or_else(|e| match e {
            std::env::VarError::NotPresent => Ok(None),
            _ => Err("invalid TQ_TRACE_QUEUE_BYTES".to_string()),
        })?;
    let (queue_bytes, queue_capacity) = queue_budget(configured.as_deref())?;
    fs::create_dir_all(&directory).map_err(|e| e.to_string())?;
    let mut random = [0u8; 16];
    File::open("/dev/urandom")
        .and_then(|mut file| file.read_exact(&mut random))
        .map_err(|e| e.to_string())?;
    let origin = [
        u64::from_le_bytes(random[..8].try_into().unwrap()),
        u64::from_le_bytes(random[8..].try_into().unwrap()),
    ];
    let wall_before = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|e| e.to_string())?
        .as_nanos();
    let mono = now();
    let wall_after = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|e| e.to_string())?
        .as_nanos();
    let pid = std::process::id();
    let path = directory.join(format!("trace-{pid}-{:016x}.jsonl", origin[0]));
    let mut options = OpenOptions::new();
    options.create_new(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = BufWriter::new(options.open(&path).map_err(|e| e.to_string())?);
    let metadata = serde_json::json!({
        "type":"metadata", "schema":"tq.events.v1", "pid":pid, "origin":origin,
        "clock":"CLOCK_MONOTONIC", "clock_monotonic_ns":mono,
        "clock_wall_ns":((wall_before + wall_after) / 2) as u64,
        "clock_anchor_uncertainty_ns":(wall_after - wall_before) as u64,
        "context_columns":["origin_hi","origin_lo","api","chunk","rpc","su","connection","exchange"],
        "node_rank":std::env::var("TQ_TRACE_NODE_RANK").ok(),
        "host":std::env::var("TQ_TRACE_HOST").ok(),
        "source_commit":std::env::var("TQ_SOURCE_COMMIT").ok(),
        "span_usage_columns":["thread_minor_faults","thread_major_faults","thread_user_ns","thread_system_ns"],
        "span_usage_available":cfg!(target_os="linux"),
        "span_cpu_clock":"CLOCK_THREAD_CPUTIME_ID; optional cpu_ns is same-thread elapsed CPU time",
        "queue_command_bytes":queue_bytes,
        "queue_capacity":queue_capacity,
        "queue_command_size_bytes":std::mem::size_of::<Command>(),
        "queue_batch_bytes":queue_bytes,
        "queue_batch_events":EVENTS_PER_BATCH,
        "time_unit":"ns", "max_bytes":256*1024*1024,
        "scope":"software events; completion is not pure wire or DMA time"
    });
    let mut header = serde_json::to_vec(&metadata).map_err(|e| e.to_string())?;
    header.push(b'\n');
    file.write_all(&header)
        .and_then(|_| file.flush())
        .map_err(|e| e.to_string())?;
    let (sender, receiver) = mpsc::sync_channel(queue_capacity);
    let dropped = Arc::new(AtomicU64::new(0));
    let lost = dropped.clone();
    std::thread::Builder::new().name("tq-trace-writer".into()).spawn(move || {
        let mut written = header.len();
        let mut error = None;
        let mut scratch = Vec::new();
        loop {
            match receiver.recv_timeout(Duration::from_millis(100)) {
                Ok(Command::Event(event)) => {
                    write_event(&event, &mut file, &mut scratch, &mut written, &mut error, &lost);
                }
                Ok(Command::Batch(batch)) => {
                    for event in &batch.events {
                        write_event(event, &mut file, &mut scratch, &mut written, &mut error, &lost);
                    }
                }
                Ok(Command::Flush(ack)) => {
                    let checkpoint = serde_json::json!({"type":"checkpoint","t":now(),"dropped":lost.load(Ordering::Relaxed),"error":error});
                    let result = serde_json::to_vec(&checkpoint).map_err(|e| e.to_string())
                        .and_then(|mut bytes| {
                            bytes.push(b'\n');
                            if written + bytes.len() > 256 * 1024 * 1024 {return Err("trace output budget exceeded".into());}
                            written += bytes.len();
                            file.write_all(&bytes).and_then(|_| file.flush()).map_err(|e| e.to_string())
                        })
                        .and_then(|_| match &error {Some(error)=>Err(error.clone()),None if lost.load(Ordering::Relaxed)>0=>Err("trace events dropped".into()),None=>Ok(())});
                    if let Err(failure) = &result { error = Some(failure.clone()); }
                    let _ = ack.send(result);
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    if let Err(failure) = file.flush() { error = Some(failure.to_string()); }
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }
    }).map_err(|e| e.to_string())?;
    Ok(Some(Sink {
        sender,
        dropped,
        batch_available: Arc::new(AtomicUsize::new(queue_bytes)),
        origin,
        pid,
        path,
        recording: AtomicBool::new(std::env::var("TQ_TRACE_START_PAUSED").as_deref() != Ok("1")),
    }))
}

// Reuse one serialization buffer on the writer thread. Every event keeps its
// original JSON schema; batching is only a queue implementation detail.
fn write_event(
    event: &Event,
    file: &mut impl Write,
    scratch: &mut Vec<u8>,
    written: &mut usize,
    error: &mut Option<String>,
    lost: &AtomicU64,
) {
    if error.is_none() {
        scratch.clear();
        let result = serde_json::to_writer(&mut *scratch, event)
            .map_err(|failure| failure.to_string())
            .and_then(|_| {
                if *written + scratch.len() + 4096 > 256 * 1024 * 1024 {
                    return Err("trace output budget exceeded".into());
                }
                scratch.push(b'\n');
                *written += scratch.len();
                file.write_all(scratch)
                    .map_err(|failure| failure.to_string())
            });
        if let Err(failure) = result {
            *error = Some(failure);
        }
    }
    if error.is_some() {
        lost.fetch_add(1, Ordering::Relaxed);
    }
}

fn enqueue(sink: &Sink, events: impl Iterator<Item = Event>) {
    // Ordinary spans keep their inline command and allocate no batch buffer.
    if events.size_hint().1.is_some_and(|length| length <= 1) {
        for event in events {
            if sink.sender.try_send(Command::Event(event)).is_err() {
                sink.dropped.fetch_add(1, Ordering::Relaxed);
            }
        }
        return;
    }
    let mut events = events.peekable();
    let bytes = EVENTS_PER_BATCH * std::mem::size_of::<Event>();
    while events.peek().is_some() {
        let Some(credit) = BatchCredit::acquire(&sink.batch_available, bytes) else {
            // Bounded auxiliary storage is exhausted. Preserve the existing
            // inline queue capacity and its exact dropped-event accounting.
            for event in events {
                if sink.sender.try_send(Command::Event(event)).is_err() {
                    sink.dropped.fetch_add(1, Ordering::Relaxed);
                }
            }
            return;
        };
        let mut batch = EventBatch {
            events: Vec::with_capacity(EVENTS_PER_BATCH),
            _credit: credit,
        };
        batch.events.extend(events.by_ref().take(EVENTS_PER_BATCH));
        let count = batch.events.len() as u64;
        if sink.sender.try_send(Command::Batch(batch)).is_err() {
            // The rejected command drops its allocation and returns the credit.
            sink.dropped.fetch_add(count, Ordering::Relaxed);
        }
    }
}

#[cfg(feature = "ucx")]
pub(crate) struct Sample {
    pub context: Context,
    pub start: u64,
    pub duration: u64,
    pub bytes: u64,
    pub status: i32,
    pub values: [u64; 4],
}

#[cfg(feature = "ucx")]
pub(crate) fn record_many(name: &'static str, samples: impl Iterator<Item = Sample>) {
    let Some(sink) = sink().filter(|sink| sink.recording.load(Ordering::Acquire)) else {
        return;
    };
    // The capture gate changes only between completed rounds. Check process
    // identity once per synchronous emission, not once for every native Read.
    let thread = THREAD.with(|value| *value);
    #[cfg(target_os = "linux")]
    let tid = Some(NATIVE_THREAD.with(|value| *value));
    #[cfg(not(target_os = "linux"))]
    let tid = None;
    enqueue(
        sink,
        samples.map(|sample| Event {
            t: sample.start,
            d: sample.duration,
            thread,
            tid,
            n: name,
            c: sample.context,
            b: sample.bytes,
            s: sample.status,
            v: sample.values,
            cpu_ns: None,
        }),
    );
}

fn sink() -> Option<&'static Sink> {
    match SINK.get_or_init(initialize) {
        Ok(Some(sink)) if sink.pid == std::process::id() => Some(sink),
        _ => None,
    }
}

pub fn enabled() -> bool {
    sink().is_some_and(|sink| sink.recording.load(Ordering::Acquire))
}
pub fn available() -> bool {
    sink().is_some()
}
/// Diagnostic process-wide gate. The harness changes it only between completed rounds.
pub fn set_recording(active: bool) -> std::result::Result<(), String> {
    configured()?;
    let Some(sink) = sink() else {
        return Err("trace recorder is not configured".into());
    };
    sink.recording.store(active, Ordering::Release);
    if !active {
        flush()?;
    }
    Ok(())
}
pub fn configured() -> std::result::Result<bool, String> {
    match SINK.get_or_init(initialize) {
        Err(error) => Err(error.clone()),
        Ok(Some(sink)) if sink.pid != std::process::id() => {
            Err("trace recorder inherited across fork".into())
        }
        Ok(value) => Ok(value.is_some()),
    }
}
pub fn id() -> u64 {
    // Connections created in the warm-up round still need stable identities later.
    if available() {
        IDS.fetch_add(1, Ordering::Relaxed)
    } else {
        0
    }
}
pub fn context() -> Context {
    CONTEXT.with(Cell::get)
}

pub struct Guard {
    previous: Context,
    _local: PhantomData<Rc<()>>,
}
pub fn enter(value: Context) -> Guard {
    Guard {
        previous: CONTEXT.with(|slot| slot.replace(value)),
        _local: PhantomData,
    }
}
impl Drop for Guard {
    fn drop(&mut self) {
        CONTEXT.with(|slot| slot.set(self.previous));
    }
}

pub fn namespaced_context() -> Context {
    let mut value = context();
    if value.0[..2] == [0, 0]
        && let Some(sink) = sink()
    {
        value.0[..2].copy_from_slice(&sink.origin);
    }
    value
}

pub fn api_context() -> Context {
    let mut value = Context::default();
    if let Some(sink) = sink() {
        value.0[..2].copy_from_slice(&sink.origin);
        value.0[2] = id();
    }
    value
}

pub fn chunk(value: u64) {
    if enabled() {
        CONTEXT.with(|slot| {
            let mut c = slot.get();
            c.0[3] = value;
            slot.set(c);
        });
    }
}

pub fn record(
    name: &'static str,
    start: u64,
    duration: u64,
    bytes: u64,
    status: i32,
    values: [u64; 4],
) {
    record_with_cpu(name, start, duration, bytes, status, values, None);
}

fn record_with_cpu(
    name: &'static str,
    start: u64,
    duration: u64,
    bytes: u64,
    status: i32,
    values: [u64; 4],
    cpu_ns: Option<u64>,
) {
    if let Some(sink) = sink().filter(|sink| sink.recording.load(Ordering::Acquire)) {
        let event = Event {
            t: start,
            d: duration,
            thread: THREAD.with(|value| *value),
            tid: {
                #[cfg(target_os = "linux")]
                {
                    Some(NATIVE_THREAD.with(|value| *value))
                }
                #[cfg(not(target_os = "linux"))]
                {
                    None
                }
            },
            n: name,
            c: context(),
            b: bytes,
            s: status,
            v: values,
            cpu_ns,
        };
        enqueue(sink, std::iter::once(event));
    }
}

fn thread_cpu_ns() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let mut value = std::mem::MaybeUninit::<libc::timespec>::uninit();
        if unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, value.as_mut_ptr()) } == 0 {
            let value = unsafe { value.assume_init() };
            return (value.tv_sec as u64)
                .checked_mul(1_000_000_000)?
                .checked_add(value.tv_nsec as u64);
        }
    }
    None
}

fn thread_usage() -> [u64; 4] {
    #[cfg(target_os = "linux")]
    {
        let mut usage = std::mem::MaybeUninit::<libc::rusage>::uninit();
        if unsafe { libc::getrusage(libc::RUSAGE_THREAD, usage.as_mut_ptr()) } == 0 {
            let usage = unsafe { usage.assume_init() };
            return [
                usage.ru_minflt as u64,
                usage.ru_majflt as u64,
                usage.ru_utime.tv_sec as u64 * 1_000_000_000 + usage.ru_utime.tv_usec as u64 * 1000,
                usage.ru_stime.tv_sec as u64 * 1_000_000_000 + usage.ru_stime.tv_usec as u64 * 1000,
            ];
        }
    }
    [u64::MAX; 4] // explicit unavailable sentinel, never a fabricated zero
}

pub struct Span {
    name: &'static str,
    start: u64,
    bytes: u64,
    context: Context,
    usage: [u64; 4],
    cpu_start: Option<u64>,
    thread: u64,
}
impl Span {
    pub fn new(name: &'static str, bytes: u64) -> Self {
        Self {
            name,
            start: if enabled() { now() } else { 0 },
            bytes,
            context: namespaced_context(),
            usage: if enabled() { thread_usage() } else { [0; 4] },
            cpu_start: if enabled() { thread_cpu_ns() } else { None },
            thread: if enabled() { THREAD.with(|id| *id) } else { 0 },
        }
    }
    pub fn finish(mut self, status: i32) {
        self.end(status);
        self.start = 0;
    }
    pub fn set_bytes(&mut self, bytes: u64) {
        self.bytes = bytes;
    }
    fn end(&self, status: i32) {
        if self.start != 0 {
            let _scope = enter(self.context);
            let same_thread = THREAD.with(|id| *id) == self.thread;
            let cpu_ns = self
                .cpu_start
                .zip(thread_cpu_ns())
                .filter(|_| same_thread)
                .and_then(|(start, end)| end.checked_sub(start));
            let end_usage = thread_usage();
            record_with_cpu(
                self.name,
                self.start,
                now().saturating_sub(self.start),
                self.bytes,
                status,
                std::array::from_fn(|i| {
                    if !same_thread || end_usage[i] == u64::MAX || self.usage[i] == u64::MAX {
                        u64::MAX
                    } else {
                        end_usage[i].saturating_sub(self.usage[i])
                    }
                }),
                cpu_ns,
            );
        }
    }
}

impl Drop for Span {
    fn drop(&mut self) {
        self.end(if std::thread::panicking() { -1 } else { 2 });
    }
}

pub fn flush() -> std::result::Result<String, String> {
    match SINK.get_or_init(initialize) {
        Err(error) => Err(error.clone()),
        Ok(None) => Ok(String::new()),
        Ok(Some(sink)) => {
            if sink.pid != std::process::id() {
                return Err("trace recorder inherited across fork".into());
            }
            let (ack, wait) = mpsc::channel();
            sink.sender
                .try_send(Command::Flush(ack))
                .map_err(|e| e.to_string())?;
            wait.recv_timeout(Duration::from_secs(5))
                .map_err(|e| e.to_string())??;
            Ok(sink.path.to_string_lossy().into_owned())
        }
    }
}

/// The header is decoded only in diagnostic mode, before the handler owns it.
pub fn packet_context(header: &[u8]) -> Option<Context> {
    if !enabled() {
        return None;
    }
    #[derive(Deserialize)]
    struct Header {
        #[serde(default)]
        trace: Option<Context>,
    }
    let mut incoming = rmp_serde::from_slice::<Header>(header).ok()?.trace?;
    incoming.0[6..].copy_from_slice(&context().0[6..]);
    Some(incoming)
}

pub fn annotate(header: &mut Vec<u8>, context: Context) {
    if !enabled() {
        return;
    }
    if let Ok(rmpv::Value::Map(mut entries)) = rmp_serde::from_slice::<rmpv::Value>(header) {
        entries.retain(|(key, _)| key.as_str() != Some("trace"));
        entries.push((
            "trace".into(),
            rmpv::Value::Array(context.0.into_iter().map(rmpv::Value::from).collect()),
        ));
        if let Ok(value) = rmp_serde::to_vec(&rmpv::Value::Map(entries)) {
            *header = value;
        }
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;

    fn test_sink(slots: usize, bytes: usize) -> (Sink, mpsc::Receiver<Command>) {
        let (sender, receiver) = mpsc::sync_channel(slots);
        (
            Sink {
                sender,
                dropped: Arc::new(AtomicU64::new(0)),
                batch_available: Arc::new(AtomicUsize::new(bytes)),
                origin: [1, 2],
                pid: std::process::id(),
                path: PathBuf::new(),
                recording: AtomicBool::new(true),
            },
            receiver,
        )
    }

    fn event(index: u64) -> Event {
        Event {
            t: 1000 + index,
            d: index,
            thread: 7,
            tid: Some(11),
            n: "test",
            c: Context([1, 2, 3, index, 5, 6, 7, 8]),
            b: index * 13,
            s: if index.is_multiple_of(2) { 0 } else { -1 },
            v: [index, index + 1, index + 2, index + 3],
            cpu_ns: None,
        }
    }

    #[test]
    fn batches_preserve_every_event_and_flush_order_and_hold_credit_until_drop() {
        let bytes = 2 * EVENTS_PER_BATCH * std::mem::size_of::<Event>();
        let (sink, receiver) = test_sink(3, bytes);
        enqueue(&sink, (0..67).map(event));
        assert_eq!(sink.batch_available.load(Ordering::Relaxed), 0);
        let (ack, _) = mpsc::channel();
        sink.sender.try_send(Command::Flush(ack)).ok().unwrap();
        let mut observed = vec![];
        for length in [64, 3] {
            let Command::Batch(batch) = receiver.recv().unwrap() else {
                panic!("expected batch");
            };
            assert_eq!(batch.events.len(), length);
            let before = sink.batch_available.load(Ordering::Relaxed);
            observed.extend(
                batch
                    .events
                    .iter()
                    .map(|event| serde_json::to_value(event).unwrap()),
            );
            drop(batch);
            assert_eq!(
                sink.batch_available.load(Ordering::Relaxed) - before,
                bytes / 2
            );
        }
        assert!(matches!(receiver.recv().unwrap(), Command::Flush(_)));
        assert_eq!(
            observed,
            (0..67)
                .map(|i| serde_json::to_value(event(i)).unwrap())
                .collect::<Vec<_>>()
        );
        assert_eq!(sink.batch_available.load(Ordering::Relaxed), bytes);
        assert_eq!(sink.dropped.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn exhausted_batch_credit_preserves_inline_delivery() {
        let (sink, receiver) = test_sink(70, 0);
        enqueue(&sink, (0..70).map(event));
        for index in 0..70 {
            let Command::Event(received) = receiver.recv().unwrap() else {
                panic!("expected inline event");
            };
            assert_eq!(received.c.0[3], index);
        }
        assert_eq!(sink.dropped.load(Ordering::Relaxed), 0);
        assert_eq!(sink.batch_available.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn rejected_batches_release_credit_and_count_events_not_commands() {
        let bytes = EVENTS_PER_BATCH * std::mem::size_of::<Event>();
        let (sink, receiver) = test_sink(0, bytes);
        enqueue(&sink, (0..129).map(event));
        assert_eq!(sink.dropped.load(Ordering::Relaxed), 129);
        assert_eq!(sink.batch_available.load(Ordering::Relaxed), bytes);
        drop(receiver);
        enqueue(&sink, (0..65).map(event));
        assert_eq!(sink.dropped.load(Ordering::Relaxed), 194);
        assert_eq!(sink.batch_available.load(Ordering::Relaxed), bytes);
    }

    #[test]
    fn concurrent_batch_producers_share_credit_without_losing_or_reordering_events() {
        let bytes = 4 * EVENTS_PER_BATCH * std::mem::size_of::<Event>();
        let (sink, receiver) = test_sink(4096, bytes);
        std::thread::scope(|scope| {
            for thread in 0..4 {
                let sink = &sink;
                scope.spawn(move || {
                    enqueue(
                        sink,
                        (0..512).map(|i| {
                            let mut value = event(i);
                            value.thread = thread;
                            value
                        }),
                    )
                });
            }
        });
        let mut received: Vec<Vec<u64>> = vec![vec![]; 4];
        let mut collect = |event: &Event| received[event.thread as usize].push(event.c.0[3]);
        while let Ok(command) = receiver.try_recv() {
            match command {
                Command::Event(event) => collect(&event),
                Command::Batch(batch) => batch.events.iter().for_each(&mut collect),
                Command::Flush(_) => panic!("unexpected flush"),
            }
        }
        assert!(
            received
                .iter()
                .all(|events| *events == (0..512).collect::<Vec<_>>())
        );
        assert_eq!(sink.batch_available.load(Ordering::Relaxed), bytes);
        assert_eq!(sink.dropped.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn writer_keeps_json_lines_and_counts_each_rejected_event() {
        let mut file = vec![];
        let mut scratch = vec![];
        let mut written = 0;
        let mut error = None;
        let lost = AtomicU64::new(0);
        for index in 0..3 {
            write_event(
                &event(index),
                &mut file,
                &mut scratch,
                &mut written,
                &mut error,
                &lost,
            );
        }
        let decoded: Vec<serde_json::Value> = String::from_utf8(file.clone())
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(
            decoded,
            (0..3)
                .map(|i| serde_json::to_value(event(i)).unwrap())
                .collect::<Vec<_>>()
        );
        assert_eq!(written, file.len());
        let original_len = file.len();
        written = 256 * 1024 * 1024;
        for index in 3..7 {
            write_event(
                &event(index),
                &mut file,
                &mut scratch,
                &mut written,
                &mut error,
                &lost,
            );
        }
        assert!(error.as_ref().unwrap().contains("budget"));
        assert_eq!(lost.load(Ordering::Relaxed), 4);
        assert_eq!(file.len(), original_len);
    }

    #[cfg(feature = "ucx")]
    include!("../scripts/diagnostics/trace_probe.rs");

    #[test]
    fn queue_budget_is_validated_bounded_and_nonblocking() {
        let (bytes, slots) = queue_budget(None).unwrap();
        assert_eq!(bytes, 16 * 1024 * 1024);
        assert!(slots > 8192);
        assert!(slots * std::mem::size_of::<Command>() <= bytes);
        for bad in [
            "",
            "invalid",
            "-1",
            "0",
            "65535",
            "67108865",
            "18446744073709551616",
        ] {
            assert!(queue_budget(Some(bad)).is_err());
        }
        assert!(queue_budget(Some("67108864")).is_ok());
        let (_, slots) = queue_budget(Some("65536")).unwrap();
        let (sender, receiver) = mpsc::sync_channel(slots);
        let (ack, _) = mpsc::channel();
        for _ in 0..slots {
            assert!(sender.try_send(Command::Flush(ack.clone())).is_ok());
        }
        assert!(matches!(
            sender.try_send(Command::Flush(ack.clone())),
            Err(mpsc::TrySendError::Full(_))
        ));
        receiver.recv().unwrap();
        assert!(sender.try_send(Command::Flush(ack)).is_ok());
    }

    #[test]
    fn thread_cpu_clock_counts_computation_but_not_sleep() {
        let start = thread_cpu_ns().expect("Linux thread CPU clock");
        let mut value = 1u64;
        while thread_cpu_ns().unwrap() - start < 5_000_000 {
            for _ in 0..1024 {
                value = std::hint::black_box(value.wrapping_mul(3).wrapping_add(1));
            }
        }
        let busy = thread_cpu_ns().unwrap() - start;
        let before_sleep = thread_cpu_ns().unwrap();
        std::thread::sleep(Duration::from_millis(50));
        let asleep = thread_cpu_ns().unwrap() - before_sleep;
        assert!(busy >= 5_000_000);
        assert!(asleep < 5_000_000, "sleep consumed {asleep} ns of CPU");
    }
}
