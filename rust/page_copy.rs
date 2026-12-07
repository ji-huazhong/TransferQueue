// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

//! A private receive allocation is prepared once and released before publication.
use std::mem::MaybeUninit;

pub(crate) struct ColdOutput<'a> {
    bytes: &'a mut [MaybeUninit<u8>],
    #[cfg(target_os = "linux")]
    registration: Option<linux::Registration>,
}

impl<'a> ColdOutput<'a> {
    pub(crate) fn new(bytes: &'a mut [MaybeUninit<u8>]) -> Self {
        Self {
            #[cfg(target_os = "linux")]
            registration: linux::Registration::new(bytes),
            bytes,
        }
    }

    pub(crate) fn copy(&mut self, offset: usize, source: &[u8]) {
        let target = &mut self.bytes[offset..offset + source.len()];
        #[cfg(target_os = "linux")]
        if let Some(registration) = &self.registration {
            if registration.copy(source, target) {
                return;
            }
            // Closing removes the entire missing-page registration before the
            // ordinary copy can touch a page that the failed fill left missing.
            self.registration = None;
        }
        super::copy_cold(source, target);
    }
}

#[cfg(target_os = "linux")]
mod linux {
    use super::*;
    use crate::trace;
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};

    unsafe extern "C" {
        fn tq_page_fill_open() -> libc::c_int;
        fn tq_page_fill_register(fd: libc::c_int, start: usize, length: usize) -> libc::c_int;
        fn tq_page_fill_copy(
            fd: libc::c_int,
            source: *const libc::c_void,
            target: *mut libc::c_void,
            length: usize,
            page: usize,
            start: usize,
            end: usize,
        ) -> libc::ssize_t;
    }

    pub(super) struct Registration {
        fd: Option<OwnedFd>,
        page: usize,
        start: usize,
        end: usize,
    }

    impl Registration {
        pub(super) fn new(bytes: &mut [MaybeUninit<u8>]) -> Option<Self> {
            let page = usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).ok()?;
            if !page.is_power_of_two() {
                return None;
            }
            let address = bytes.as_mut_ptr() as usize;
            let start = address.checked_add(page - 1)? & !(page - 1);
            let end = address.checked_add(bytes.len())? & !(page - 1);
            if end.saturating_sub(start) < 64 * 1024 {
                return None;
            }
            let span = trace::Span::new("copy.page_fill_prepare", (end - start) as u64);
            let raw = unsafe { tq_page_fill_open() };
            if raw < 0 {
                span.finish(raw);
                return None;
            }
            let fd = unsafe { OwnedFd::from_raw_fd(raw) };
            let status = unsafe { tq_page_fill_register(fd.as_raw_fd(), start, end - start) };
            span.finish(status);
            if status != 0 {
                // Closing also removes a partially installed registration.
                return None;
            }
            Some(Self {
                fd: Some(fd),
                page,
                start,
                end,
            })
        }

        pub(super) fn copy(&self, source: &[u8], target: &mut [MaybeUninit<u8>]) -> bool {
            let mut span = trace::Span::new("copy.page_fill", 0);
            // SAFETY: ColdOutput exclusively borrows the complete allocation.
            // The source cannot alias it; only owned interior pages are managed.
            let status = unsafe {
                tq_page_fill_copy(
                    self.fd.as_ref().unwrap().as_raw_fd(),
                    source.as_ptr().cast(),
                    target.as_mut_ptr().cast(),
                    source.len(),
                    self.page,
                    self.start,
                    self.end,
                )
            };
            span.set_bytes(status.max(0) as u64);
            span.finish(status.min(0) as i32);
            status >= 0
        }
    }

    impl Drop for Registration {
        fn drop(&mut self) {
            let span = trace::Span::new("copy.page_fill_release", (self.end - self.start) as u64);
            drop(self.fd.take());
            span.finish(0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fragmented_receive_preserves_edges_and_published_bytes() {
        let length = 2 * 1024 * 1024 + 41;
        let source: Vec<_> = (0..length).map(|i| (i % 251) as u8).collect();
        let mut storage = Vec::<u8>::with_capacity(length + 10);
        storage.spare_capacity_mut()[..5].fill(MaybeUninit::new(121));
        storage.spare_capacity_mut()[length + 5..length + 10].fill(MaybeUninit::new(122));
        let target = &mut storage.spare_capacity_mut()[5..length + 5];
        {
            let mut output = ColdOutput::new(target);
            let mut start = 0;
            for size in [0, 7, 65_539, 3, 123_457, length - 189_006] {
                output.copy(start, &source[start..start + size]);
                start += size;
            }
            assert_eq!(start, length);
        }
        let actual: Vec<_> = target.iter().map(|v| unsafe { v.assume_init() }).collect();
        assert_eq!(actual, source);
        target[19].write(77);
        assert_eq!(unsafe { target[19].assume_init() }, 77);
        assert!(
            storage.spare_capacity_mut()[..5]
                .iter()
                .all(|v| unsafe { v.assume_init() } == 121)
        );
        assert!(
            storage.spare_capacity_mut()[length + 5..length + 10]
                .iter()
                .all(|v| unsafe { v.assume_init() } == 122)
        );
    }

    #[test]
    fn resident_and_overlapping_writes_fall_back_without_losing_data() {
        let mut storage = vec![MaybeUninit::new(93); 256 * 1024 + 31];
        {
            let mut output = ColdOutput::new(&mut storage);
            output.copy(5, &vec![12; 131_073]);
            output.copy(131_071, &[27; 17]);
        }
        for (index, byte) in storage.iter().enumerate() {
            let expected = if (131_071..131_088).contains(&index) {
                27
            } else if (5..131_078).contains(&index) {
                12
            } else {
                93
            };
            assert_eq!(unsafe { byte.assume_init() }, expected);
        }
    }

    #[test]
    fn abandoned_receive_removes_page_management_before_owner_reuse() {
        let length = 256 * 1024;
        let mut storage = Vec::<u8>::with_capacity(length);
        let target = &mut storage.spare_capacity_mut()[..length];
        {
            let mut output = ColdOutput::new(target);
            output.copy(17, &[3; 9]);
        }
        // Ordinary writes to untouched pages must work after an early return.
        target.fill(MaybeUninit::new(42));
        assert!(target.iter().all(|v| unsafe { v.assume_init() } == 42));
    }
}
