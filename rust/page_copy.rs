// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

//! Page preparation belongs to private allocations, not individual copies.
use std::mem::MaybeUninit;

/// Advise private transport windows before first touch and registration. The
/// kernel may keep ordinary pages; allocation and byte ownership are unchanged.
pub(crate) fn zeroed_window(length: usize) -> crate::Result<Vec<u8>> {
    let mut bytes = Vec::<u8>::new();
    bytes.try_reserve_exact(length).map_err(|e| e.to_string())?;
    advise_hugepages(&mut bytes.spare_capacity_mut()[..length]);
    bytes.resize(length, 0);
    Ok(bytes)
}

/// Advisory only: never touch payload or install missing-page handlers before
/// DMA. The exclusive slice limits the hint to complete pages owned by TQ.
pub(crate) fn advise_hugepages(bytes: &mut [MaybeUninit<u8>]) {
    #[cfg(target_os = "linux")]
    if let Some((start, end)) = linux::page_interior(bytes.as_ptr() as usize, bytes.len()) {
        linux::advise_hugepages(start, end);
    }
    #[cfg(not(target_os = "linux"))]
    let _ = bytes;
}

pub(crate) struct ColdOutput<'a> {
    bytes: &'a mut [MaybeUninit<u8>],
    pages: PageFill,
}

impl<'a> ColdOutput<'a> {
    pub(crate) fn new(bytes: &'a mut [MaybeUninit<u8>]) -> Self {
        // SAFETY: the exclusive borrow prevents access until page management ends.
        let pages = unsafe { PageFill::new(&[(bytes.as_mut_ptr() as usize, bytes.len())]) };
        Self { bytes, pages }
    }

    pub(crate) fn copy(&mut self, offset: usize, source: &[u8]) {
        let target = &mut self.bytes[offset..offset + source.len()];
        if !self.pages.try_copy(source, target) {
            super::copy_cold(source, target);
        }
    }
}

pub(crate) struct PageFill {
    #[cfg(target_os = "linux")]
    regions: std::sync::RwLock<Vec<linux::Region>>,
}

// Keep the explicit teardown boundary on platforms without page filling too.
// Linux registrations drop automatically with the guard's fields.
impl Drop for PageFill {
    fn drop(&mut self) {}
}

impl PageFill {
    /// # Safety
    /// Regions are disjoint, private allocations that outlive this guard. All
    /// writes must call try_copy first; no external reads or DMA may access them.
    pub(crate) unsafe fn new(regions: &[(usize, usize)]) -> Self {
        #[cfg(not(target_os = "linux"))]
        let _ = regions;
        Self {
            #[cfg(target_os = "linux")]
            regions: std::sync::RwLock::new(
                regions
                    .iter()
                    .filter_map(|&(address, length)| linux::Region::new(address, length))
                    .collect(),
            ),
        }
    }

    /// False permits the caller's normal copy, including its existing batching.
    /// Disjoint writers may share an edge page; their mutable slices remain exclusive.
    pub(crate) fn try_copy(&self, source: &[u8], target: &mut [MaybeUninit<u8>]) -> bool {
        assert_eq!(source.len(), target.len());
        #[cfg(target_os = "linux")]
        {
            let filled = {
                let regions = self.regions.read().unwrap_or_else(|e| e.into_inner());
                let Some(region) = regions.iter().find(|r| r.covers(target)) else {
                    return false;
                };
                region.copy(source, target)
            };
            if filled {
                return true;
            }
            // Wait for every in-progress fill before closing descriptors. No
            // ordinary fallback can fault on a still-managed missing page.
            self.regions
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .clear();
        }
        false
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

    pub(super) fn page_interior(address: usize, length: usize) -> Option<(usize, usize)> {
        let page = usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).ok()?;
        if !page.is_power_of_two() {
            return None;
        }
        let start = address.checked_next_multiple_of(page)?;
        let end = address.checked_add(length)? & !(page - 1);
        (start < end).then_some((start, end))
    }

    pub(super) fn advise_hugepages(start: usize, end: usize) -> Option<usize> {
        let size = super::super::page_table_span()?;
        let aligned = start.checked_next_multiple_of(size)?;
        if end.saturating_sub(aligned) < size {
            return None;
        }
        let policy = std::fs::read_to_string("/sys/kernel/mm/transparent_hugepage/enabled")
            .unwrap_or_default();
        if !(policy.contains("[always]") || policy.contains("[madvise]"))
            || unsafe { libc::prctl(libc::PR_GET_THP_DISABLE, 0, 0, 0, 0) } != 0
        {
            return None;
        }
        // Let ordinary faults allocate huge pages under the existing kernel
        // policy. UFFDIO_COPY instead installs one base page at a time.
        let span = trace::Span::new("copy.hugepage_advice", (end - start) as u64);
        let status =
            unsafe { libc::madvise(start as *mut libc::c_void, end - start, libc::MADV_HUGEPAGE) };
        span.finish(status);
        (status == 0).then_some(size)
    }

    pub(super) struct Region {
        // Without a missing-page registration, ordinary writes follow the
        // advised kernel policy; actual huge-page allocation is best effort.
        fd: Option<OwnedFd>,
        allocation: std::ops::Range<usize>,
        page_bytes: usize,
        page_span: usize,
        start: usize,
        end: usize,
    }

    impl Region {
        pub(super) fn new(address: usize, length: usize) -> Option<Self> {
            let page = usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).ok()?;
            if !page.is_power_of_two() {
                return None;
            }
            let allocation = address..address.checked_add(length)?;
            let start = address.checked_add(page - 1)? & !(page - 1);
            let end = allocation.end & !(page - 1);
            if end.saturating_sub(start) < 64 * 1024 {
                return None;
            }
            let mut region = Self {
                fd: None,
                allocation,
                page_bytes: page,
                page_span: page,
                start,
                end,
            };
            if let Some(span) = advise_hugepages(start, end) {
                region.page_span = span;
                return Some(region);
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
            region.fd = Some(fd);
            Some(region)
        }

        pub(super) fn covers(&self, target: &[MaybeUninit<u8>]) -> bool {
            let address = target.as_ptr() as usize;
            address >= self.allocation.start
                && address <= self.allocation.end
                && target.len() <= self.allocation.end - address
        }

        pub(super) fn copy(&self, source: &[u8], target: &mut [MaybeUninit<u8>]) -> bool {
            let Some(fd) = &self.fd else {
                // Only the complete aligned interior can use huge pages. Batch
                // faults in the partial edge pages through the existing copy path.
                let address = target.as_ptr() as usize;
                let first = self.start.next_multiple_of(self.page_span);
                let last = self.end & !(self.page_span - 1);
                let before = first.saturating_sub(address).min(target.len());
                let after = last.saturating_sub(address).min(target.len()).max(before);
                let (head, rest) = target.split_at_mut(before);
                let (middle, tail) = rest.split_at_mut(after - before);
                super::super::copy_cold(&source[..before], head);
                self.copy_advised(&source[before..after], middle);
                super::super::copy_cold(&source[after..], tail);
                return true;
            };
            let mut span = trace::Span::new("copy.page_fill", 0);
            // SAFETY: the owner routes every write through PageFill and retains
            // all allocations. The exclusive destination cannot alias the source.
            let status = unsafe {
                tq_page_fill_copy(
                    fd.as_raw_fd(),
                    source.as_ptr().cast(),
                    target.as_mut_ptr().cast(),
                    source.len(),
                    self.page_span,
                    self.start,
                    self.end,
                )
            };
            span.set_bytes(status.max(0) as u64);
            span.finish(status.min(0) as i32);
            status >= 0
        }

        fn copy_advised(&self, source: &[u8], mut target: &mut [MaybeUninit<u8>]) {
            let mut residency =
                vec![0u8; target.len().min(self.page_span).div_ceil(self.page_bytes)];
            let mut offset = 0;
            while !target.is_empty() {
                let address = target.as_ptr() as usize;
                let length = target.len().min(self.page_span - address % self.page_span);
                let (part, rest) = target.split_at_mut(length);
                let first = part.len().min(self.page_bytes - address % self.page_bytes);
                // First touch may back the whole huge page. If it did not,
                // batch the remaining faults instead of assuming advice succeeded.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        source.as_ptr().add(offset),
                        part.as_mut_ptr().cast(),
                        first,
                    );
                }
                let tail = &mut part[first..];
                let resident = tail.len() < super::super::KERNEL_COPY_MIN || {
                    let span = trace::Span::new("copy.page_residency", tail.len() as u64);
                    // SAFETY: the first fragment ends on a base-page boundary;
                    // the private allocation covers the query and its result array.
                    let status = unsafe {
                        libc::mincore(tail.as_mut_ptr().cast(), tail.len(), residency.as_mut_ptr())
                    };
                    span.finish(status);
                    status != 0
                        || residency[..tail.len().div_ceil(self.page_bytes)]
                            .iter()
                            .all(|byte| byte & 1 != 0)
                };
                let input = &source[offset + first..offset + length];
                if resident {
                    // Matching disjoint slices stay borrowed through this copy.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            input.as_ptr(),
                            tail.as_mut_ptr().cast(),
                            tail.len(),
                        );
                    }
                } else {
                    super::super::copy_cold(input, tail);
                }
                target = rest;
                offset += length;
            }
        }
    }

    impl Drop for Region {
        fn drop(&mut self) {
            let Some(fd) = self.fd.take() else {
                return;
            };
            let span = trace::Span::new("copy.page_fill_release", (self.end - self.start) as u64);
            drop(fd);
            span.finish(0);
        }
    }

    #[cfg(test)]
    #[test]
    fn advised_copy_handles_missing_base_pages_and_resident_overwrites() {
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
        let span = 32 * page;
        let length = 3 * span + page;
        let pointer = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                length,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        assert_ne!(pointer, libc::MAP_FAILED);
        struct Mapping(*mut libc::c_void, usize);
        impl Drop for Mapping {
            fn drop(&mut self) {
                unsafe { libc::munmap(self.0, self.1) };
            }
        }
        let _mapping = Mapping(pointer, length);
        // Exercise actual missing base pages regardless of the host THP policy.
        assert_eq!(
            unsafe { libc::madvise(pointer, length, libc::MADV_NOHUGEPAGE) },
            0
        );
        let address = pointer as usize;
        let region = Region {
            fd: None,
            allocation: address..address + length,
            page_bytes: page,
            page_span: span,
            start: address,
            end: address + length,
        };
        let output =
            unsafe { std::slice::from_raw_parts_mut(pointer.cast::<MaybeUninit<u8>>(), length) };
        output[0].write(13);
        output[length - 1].write(17);
        let mut source: Vec<u8> = (0..length - 2).map(|n| (n % 251) as u8).collect();
        for value in [None, Some(79)] {
            if let Some(value) = value {
                source.fill(value);
            }
            assert!(region.copy(&source, &mut output[1..length - 1]));
            assert!(
                output[1..length - 1]
                    .iter()
                    .zip(&source)
                    .all(|(actual, expected)| unsafe { actual.assume_init() } == *expected)
            );
            assert_eq!(unsafe { output[0].assume_init() }, 13);
            assert_eq!(unsafe { output[length - 1].assume_init() }, 17);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transport_windows_are_initialized_before_publication() {
        for length in [0, 31, 65_539, 6 * 1024 * 1024 + 41] {
            let mut bytes = zeroed_window(length).unwrap();
            assert_eq!(bytes.len(), length);
            assert!(bytes.iter().all(|&byte| byte == 0));
            bytes.fill(73);
            assert!(bytes.iter().all(|&byte| byte == 73));
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn window_advice_excludes_partial_allocator_pages() {
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
        assert_eq!(linux::page_interior(page, 0), None);
        assert_eq!(linux::page_interior(page + 1, page), None);
        assert_eq!(
            linux::page_interior(page + 1, 3 * page),
            Some((2 * page, 4 * page))
        );
        assert_eq!(linux::page_interior(page, page), Some((page, 2 * page)));
        assert_eq!(linux::page_interior(usize::MAX - page, 2 * page), None);
    }

    #[test]
    fn parallel_scatter_keeps_shared_edge_pages_and_permuted_ranges_intact() {
        let length = 6 * 1024 * 1024 + 41;
        let source: Vec<_> = (0..length).map(|i| (i % 251) as u8).collect();
        let mut storage = Vec::<u8>::with_capacity(length);
        let target = &mut storage.spare_capacity_mut()[..length];
        // SAFETY: the pool completes every disjoint write before this guard drops.
        let pages = unsafe { PageFill::new(&[(target.as_mut_ptr() as usize, length)]) };
        let split = 1_048_579;
        let (left, right) = target.split_at_mut(split);
        super::super::CopyExecutor::new(4)
            .unwrap()
            .scatter(&source, vec![right, left], Some(&pages), "test.page_fill")
            .unwrap();
        drop(pages);
        let actual: Vec<_> = target.iter().map(|v| unsafe { v.assume_init() }).collect();
        assert_eq!(&actual[..split], &source[length - split..]);
        assert_eq!(&actual[split..], &source[..length - split]);
    }

    #[test]
    fn concurrent_resident_page_fallback_drains_fills_before_normal_writes() {
        let length = 4 * 262_147;
        let mut cold = Vec::<u8>::with_capacity(length);
        let cold = &mut cold.spare_capacity_mut()[..length];
        let mut resident = vec![MaybeUninit::new(99); length];
        // SAFETY: all writers use the guard, drain, then release page management.
        let pages = unsafe {
            PageFill::new(&[
                (cold.as_mut_ptr() as usize, length),
                (resident.as_mut_ptr() as usize, length),
            ])
        };
        let barrier = std::sync::Barrier::new(8);
        std::thread::scope(|scope| {
            for (index, part) in cold
                .chunks_mut(262_147)
                .chain(resident.chunks_mut(262_147))
                .enumerate()
            {
                let pages = &pages;
                let barrier = &barrier;
                scope.spawn(move || {
                    let source = vec![index as u8; part.len()];
                    barrier.wait();
                    if !pages.try_copy(&source, part) {
                        super::super::copy_cold(&source, part);
                    }
                });
            }
        });
        drop(pages);
        for (index, part) in cold
            .chunks(262_147)
            .chain(resident.chunks(262_147))
            .enumerate()
        {
            assert!(
                part.iter()
                    .all(|v| unsafe { v.assume_init() } == index as u8)
            );
        }
        cold.fill(MaybeUninit::new(42));
        resident.fill(MaybeUninit::new(43));
    }

    #[test]
    fn fragmented_receive_preserves_edges_and_published_bytes() {
        let length = 6 * 1024 * 1024 + 41;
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
        let length = 6 * 1024 * 1024;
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
