// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

//! One lazy context per client or listener; each RPC owner keeps its own worker.
use super::*;
use std::sync::Mutex;

unsafe extern "C" {
    fn tq_ucx_shared_context_open(error: *mut *const c_char, tracing: c_int) -> *mut c_void;
    fn tq_ucx_context_release(context: *mut c_void);
    fn tq_ucx_open_shared(context: *mut c_void, error: *mut *const c_char) -> *mut c_void;
}

struct Context {
    native: NonNull<c_void>,
    pid: u32,
}

// SAFETY: construction queries UCX and accepts only MULTI contexts. Workers
// and their endpoints remain separate, serialized owners; C retains a context
// reference until the last worker and all its registrations have drained.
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
            return Ok(Some(Self {
                native,
                pid: std::process::id(),
            }));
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
        let span = trace::Span::new("ucx.worker_open", 0);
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
        // Only context initialization is serialized. Independent worker creation
        // and all later progress occur outside the factory lock.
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
}

#[cfg(test)]
mod tests {
    use super::*;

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
