// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

//! Lazy native resources per client or listener; RPC owners keep separate state.
use super::*;
use std::sync::Mutex;

unsafe extern "C" {
    fn tq_ucx_shared_context_open(error: *mut *const c_char, tracing: c_int) -> *mut c_void;
    fn tq_ucx_shared_worker_open(context: *mut c_void, error: *mut *const c_char) -> c_int;
    fn tq_ucx_context_release(context: *mut c_void);
    fn tq_ucx_open_shared(context: *mut c_void, error: *mut *const c_char) -> *mut c_void;
}

struct Context {
    native: NonNull<c_void>,
    pid: u32,
}

// SAFETY: contexts are MULTI; C serializes worker calls with one mutex. Each RPC
// owner keeps its own state; callbacks publish completion atomically.
// C retains native resources until all owners and registrations have drained.
unsafe impl Send for Context {}
unsafe impl Sync for Context {}

impl Context {
    fn open() -> Result<Option<Self>> {
        let span = trace::Span::new("ucx.context_open", 0);
        let mut error = std::ptr::null();
        let native =
            unsafe { tq_ucx_shared_context_open(&mut error, i32::from(trace::available())) };
        if let Some(native) = NonNull::new(native) {
            span.finish(0);
            let context = Self {
                native,
                pid: std::process::id(),
            };
            let worker = trace::Span::new("ucx.worker_open", 0);
            if unsafe { tq_ucx_shared_worker_open(native.as_ptr(), &mut error) } != 0 {
                worker.finish(0);
                return Ok(Some(context));
            }
            worker.finish(if error.is_null() { 1 } else { -1 });
            return if error.is_null() {
                Ok(None)
            } else {
                Err(unsafe { CStr::from_ptr(error) }
                    .to_string_lossy()
                    .into_owned())
            };
        }
        if error.is_null() {
            span.finish(1); // This UCX build requires independent contexts.
            return Ok(None);
        }
        span.finish(-1);
        Err(unsafe { CStr::from_ptr(error) }
            .to_string_lossy()
            .into_owned())
    }

    fn open_channel(&self) -> Result<Channel> {
        let span = trace::Span::new("ucx.owner_open", 0);
        let mut error = std::ptr::null();
        let channel = NonNull::new(unsafe { tq_ucx_open_shared(self.native.as_ptr(), &mut error) })
            .ok_or_else(|| {
                unsafe { CStr::from_ptr(error) }
                    .to_string_lossy()
                    .into_owned()
            })?;
        span.finish(0);
        Ok(Channel(channel, true))
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        if self.pid == std::process::id() {
            unsafe { tq_ucx_context_release(self.native.as_ptr()) };
        }
    }
}

#[derive(Default)]
enum State {
    #[default]
    New,
    Shared(Arc<Context>),
    Private,
}

#[derive(Default)]
pub(crate) struct SharedContext(Mutex<State>);

impl SharedContext {
    pub(crate) fn close(&self) {
        let previous = std::mem::replace(
            &mut *self.0.lock().unwrap_or_else(|e| e.into_inner()),
            State::Private,
        );
        drop(previous);
    }

    #[cfg(test)]
    pub(super) fn is_shared(&self) -> bool {
        matches!(*self.0.lock().unwrap(), State::Shared(_))
    }

    pub(super) fn open_channel(&self) -> Result<Channel> {
        let context = {
            let mut state = self
                .0
                .lock()
                .map_err(|_| "UCX context initialization failed")?;
            if matches!(*state, State::New) {
                *state = Context::open()?.map_or(State::Private, |c| State::Shared(Arc::new(c)));
            }
            match &*state {
                State::Shared(context) => Some(Arc::clone(context)),
                State::Private => None,
                State::New => unreachable!(),
            }
        };
        // Only native initialization is serialized. Owner creation and all
        // later progress occur outside the factory lock.
        match context {
            Some(context) => context.open_channel(),
            None => Channel::open_mode(true),
        }
    }
}

#[cfg(test)]
impl Channel {
    pub(super) fn context_identity(&self) -> usize {
        unsafe extern "C" {
            fn tq_ucx_context_identity(channel: *mut c_void) -> *const c_void;
        }
        unsafe { tq_ucx_context_identity(self.as_ptr()) as usize }
    }

    pub(super) fn worker_identity(&self) -> usize {
        unsafe extern "C" {
            fn tq_ucx_worker_identity(channel: *mut c_void) -> *const c_void;
        }
        unsafe { tq_ucx_worker_identity(self.as_ptr()) as usize }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multi_context_shares_a_worker_without_multi_worker_support() {
        let mut error = std::ptr::null();
        let native = NonNull::new(unsafe { tq_ucx_shared_context_open(&mut error, 0) });
        let Some(native) = native else {
            assert!(error.is_null(), "context initialization failed");
            return;
        };
        let context = Context {
            native,
            pid: std::process::id(),
        };
        // SERIALIZED is supported even in builds lacking MULTI workers. A
        // successful context must not silently lose its shared cache here.
        assert_ne!(
            unsafe { tq_ucx_shared_worker_open(native.as_ptr(), &mut error) },
            0
        );
        let first = context.open_channel().unwrap();
        let second = context.open_channel().unwrap();
        assert_eq!(first.worker_identity(), second.worker_identity());
    }

    #[test]
    fn concurrent_owners_keep_tags_and_completions_separate() {
        let factory = Arc::new(SharedContext::default());
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let start = Arc::new(std::array::from_fn::<_, 4, _>(|_| {
            crate::transport::probe_gate::StartGate::new(4)
        }));
        let timeout = Duration::from_secs(10);
        let server_factory = Arc::clone(&factory);
        let server = thread::spawn(move || {
            let mut sessions = vec![];
            for _ in 0..4 {
                let (stream, _) = listener.accept().unwrap();
                let factory = Arc::clone(&server_factory);
                sessions.push(thread::spawn(move || {
                    let mut connection = Connection::finish_handshake(
                        factory.open_channel().unwrap(),
                        stream,
                        timeout,
                        true,
                        0,
                    )
                    .unwrap();
                    for _ in 0..4 {
                        let packet = connection.receive(timeout).unwrap().unwrap();
                        connection.send(&packet).unwrap();
                    }
                }));
            }
            for session in sessions {
                session.join().unwrap();
            }
        });
        let clients: Vec<_> = (0..4u8)
            .map(|id| {
                let factory = Arc::clone(&factory);
                let start = Arc::clone(&start);
                thread::spawn(move || {
                    let (channel, stream) =
                        connect_prepared(address, timeout, || factory.open_channel()).unwrap();
                    let mut connection =
                        Connection::finish_handshake(channel, stream, timeout, false, 0).unwrap();
                    for round in 0..4u8 {
                        connection.channel.flush(timeout).unwrap();
                        let length = [0, 37, 64 * 1024 + 7, 2 * 1024 * 1024 + 19]
                            [(round as usize + id as usize) % 4];
                        let packet = vec![vec![id, round], vec![id * 16 + round; length]];
                        start[round as usize].wait(timeout).unwrap();
                        connection.send(&packet).unwrap();
                        assert_eq!(connection.receive(timeout).unwrap().unwrap(), packet);
                    }
                })
            })
            .collect();
        for client in clients {
            client.join().unwrap();
        }
        server.join().unwrap();
    }

    #[test]
    fn endpoint_preparation_timeout_drains_unfinished_wireup() {
        let remote = Channel::open_mode(true).unwrap();
        let local = Channel::open_mode(true).unwrap();
        assert!(local.flush(Duration::from_millis(10)).is_err());
        let mut address = std::ptr::null_mut();
        let mut length = 0;
        check(unsafe {
            tq_ucx_address(
                remote.as_ptr(),
                &mut address,
                &mut length,
                std::ptr::null_mut(),
            )
        })
        .unwrap();
        let status = unsafe { tq_ucx_connect(local.as_ptr(), address, std::ptr::null_mut()) };
        unsafe { tq_ucx_release_address(remote.as_ptr(), address) };
        check(status).unwrap();
        // The remote worker never progresses its wireup. Timeout must close
        // and drain the local endpoint before either native owner is dropped.
        assert!(local.flush(Duration::ZERO).is_err());
        let status = unsafe { tq_ucx_flush(local.as_ptr(), 0.01) };
        assert_ne!(unsafe { tq_ucx_timeout(status) }, 0);
        assert_eq!(unsafe { tq_ucx_flush(local.as_ptr(), 1.0) }, status);
        drop(local);
        drop(remote);
    }

    #[test]
    fn factory_close_retains_live_owners_and_private_fallback() {
        for initial in [State::New, State::Private] {
            let factory = SharedContext(Mutex::new(initial));
            let first = factory.open_channel().unwrap();
            let second = factory.open_channel().unwrap();
            assert_eq!(
                first.context_identity() == second.context_identity(),
                factory.is_shared()
            );
            assert_eq!(
                first.worker_identity() == second.worker_identity(),
                factory.is_shared()
            );
            if factory.is_shared() {
                assert_ne!(unsafe { tq_ucx_receive_tag(first.as_ptr()) }, unsafe {
                    tq_ucx_receive_tag(second.as_ptr())
                });
            }
            let creator = match &*factory.0.lock().unwrap() {
                State::Shared(context) => Some(Arc::downgrade(context)),
                _ => None,
            };
            factory.close();
            assert!(creator.is_none_or(|creator| creator.upgrade().is_none()));
            // Both native owners outlive the factory reference and retain
            // usable contexts, including the unsupported-sharing path.
            for channel in [first, second] {
                let mut bytes = [0u8; 31];
                let mut region = std::ptr::null_mut();
                check(unsafe {
                    tq_ucx_region_map(
                        channel.as_ptr(),
                        bytes.as_mut_ptr().cast(),
                        bytes.len(),
                        &mut region,
                    )
                })
                .unwrap();
                check(unsafe { tq_ucx_region_unmap(channel.as_ptr(), region) }).unwrap();
            }
        }
    }
}
