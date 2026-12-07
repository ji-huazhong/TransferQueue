// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

//! Private cold outputs: fill missing pages before publishing writable results.
use crate::trace;
use std::{
    cell::RefCell,
    mem::MaybeUninit,
    os::fd::{AsRawFd, FromRawFd, OwnedFd},
};

unsafe extern "C" {
    fn tq_page_copy_open() -> libc::c_int;
    fn tq_page_copy(
        fd: libc::c_int,
        source: *const libc::c_void,
        target: *mut libc::c_void,
        length: usize,
        page: usize,
    ) -> libc::ssize_t;
}

struct Copier {
    pid: u32,
    page: usize,
    fd: Option<OwnedFd>,
}

impl Copier {
    fn new() -> Self {
        let span = trace::Span::new("copy.page_fill_open", 0);
        let raw = unsafe { tq_page_copy_open() };
        span.finish(raw.min(0));
        Self {
            pid: std::process::id(),
            page: usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).unwrap_or(0),
            fd: (raw >= 0).then(|| unsafe { OwnedFd::from_raw_fd(raw) }),
        }
    }

    fn fill(&mut self, source: &[u8], target: &mut [MaybeUninit<u8>]) -> Option<usize> {
        if source.len() < 64 * 1024 || !self.page.is_power_of_two() {
            return None;
        }
        let Some(fd) = self.fd.take() else {
            return None;
        };
        // The local fd guard closes any remaining registration on unwinding.
        // C unregisters before ordinary writes; status -2 requires closing here.
        let status = unsafe {
            tq_page_copy(
                fd.as_raw_fd(),
                source.as_ptr().cast(),
                target.as_mut_ptr().cast(),
                source.len(),
                self.page,
            )
        };
        if status != -2 {
            self.fd = Some(fd);
        } else {
            drop(fd);
        }
        usize::try_from(status).ok()
    }
}

thread_local! {
    static COPIER: RefCell<Copier> = RefCell::new(Copier::new());
}

/// Return false only after every registration has been removed. The caller
/// can overwrite any partial result with its ordinary full-copy fallback.
pub(super) fn copy(parts: &mut [(&[u8], &mut [MaybeUninit<u8>])]) -> bool {
    let bytes = parts.iter().map(|(source, _)| source.len()).sum::<usize>();
    let span = trace::Span::new("copy.page_copy", bytes as u64);
    let mut sources = Vec::with_capacity(parts.len());
    let mut targets = Vec::with_capacity(parts.len());
    let mut filled = 0;
    let mut pages = 0;
    COPIER.with(|copier| {
        let mut copier = copier.borrow_mut();
        if copier.pid != std::process::id() {
            *copier = Copier::new();
        }
        for (source, target) in parts.iter_mut() {
            if let Some(bytes) = copier.fill(source, target) {
                filled += source.len();
                pages += bytes;
                continue;
            }
            sources.push(libc::iovec {
                iov_base: source.as_ptr().cast_mut().cast(),
                iov_len: source.len(),
            });
            targets.push(libc::iovec {
                iov_base: target.as_mut_ptr().cast(),
                iov_len: target.len(),
            });
        }
    });
    // Unsupported kernels, resident pages and partial fills retain the existing
    // batched self-copy. No missing-page registration survives to this syscall.
    let complete = sources.is_empty()
        || unsafe {
            libc::process_vm_writev(
                libc::getpid(),
                sources.as_ptr(),
                sources.len() as _,
                targets.as_ptr(),
                targets.len() as _,
                0,
            )
        } == (bytes - filled) as isize;
    span.finish(i32::from(!complete));
    if trace::enabled() {
        trace::record(
            "copy.page_fill_bytes",
            trace::now(),
            0,
            bytes as u64,
            0,
            [
                filled as u64,
                pages as u64,
                (bytes - filled) as u64,
                parts.len() as u64,
            ],
        );
    }
    complete
}
