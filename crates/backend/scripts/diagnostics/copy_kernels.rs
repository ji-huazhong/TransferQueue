// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

// Test-only AArch64 copy controls. No product dispatch or tuning threshold.
use std::mem::MaybeUninit;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kernel {
    Standard,
    Paired,
    StoreHint,
    LoadStoreHint,
}

impl Kernel {
    pub(crate) const ALL: [Self; 4] = [
        Self::Standard,
        Self::Paired,
        Self::StoreHint,
        Self::LoadStoreHint,
    ];
    #[cfg(feature = "ucx")]
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Standard => "standard",
            Self::Paired => "paired",
            Self::StoreHint => "store_hint",
            Self::LoadStoreHint => "load_store_hint",
        }
    }
}

// Three identical loops except for load/store hints. Deliberately no prefetch,
// CPU model test, SVE dependency or speculative reads beyond the input slice.
// This is an independent simple control, not a port of a libc implementation.
macro_rules! paired_loop {
    ($load:literal, $store:literal, $source:expr, $target:expr, $blocks:expr) => {
        // SAFETY: caller supplies blocks*128 readable and exclusive writable
        // nonoverlapping bytes. All eight vector registers and condition flags
        // are clobbered. No readonly/nomem/pure claims permit memory reordering.
        // DMB before/after applies equally to all custom controls; the helper
        // returns only after its writes are ordered before the pool's join.
        unsafe { std::arch::asm!(
            "dmb ish", "2:",
            concat!($load, " q0, q1, [{src}]"),
            concat!($load, " q2, q3, [{src}, #32]"),
            concat!($load, " q4, q5, [{src}, #64]"),
            concat!($load, " q6, q7, [{src}, #96]"),
            concat!($store, " q0, q1, [{dst}]"),
            concat!($store, " q2, q3, [{dst}, #32]"),
            concat!($store, " q4, q5, [{dst}, #64]"),
            concat!($store, " q6, q7, [{dst}, #96]"),
            "add {src}, {src}, #128", "add {dst}, {dst}, #128",
            "subs {blocks}, {blocks}, #1", "b.ne 2b", "dmb ish",
            src = inout(reg) $source => _, dst = inout(reg) $target => _,
            blocks = inout(reg) $blocks => _,
            out("v0") _, out("v1") _, out("v2") _, out("v3") _,
            out("v4") _, out("v5") _, out("v6") _, out("v7") _,
            options(nostack),
        ) }
    }
}

pub(crate) fn copy(source: &[u8], target: &mut [MaybeUninit<u8>], kernel: Kernel) {
    assert_eq!(source.len(), target.len());
    let length = source.len();
    if length == 0 {
        return;
    }
    let src = source.as_ptr();
    let dst = target.as_mut_ptr().cast::<u8>();
    // Align destination only within the validated slice. Normal host memory
    // permits unaligned SIMD source loads. Prefix/tail never cross the bounds.
    let prefix = dst.align_offset(16).min(length);
    let blocks = if kernel == Kernel::Standard {
        0
    } else {
        (length - prefix) / 128
    };
    let bulk = blocks * 128;
    // SAFETY: shared source/exclusive destination prove nonaliasing; each copy
    // covers a disjoint in-bounds subrange and initializes MaybeUninit bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(src, dst, prefix);
    }
    if blocks != 0 {
        // SAFETY: prefix and bulk are inside the validated slices.
        let (src, dst) = unsafe { (src.add(prefix), dst.add(prefix)) };
        match kernel {
            Kernel::Standard => unreachable!(),
            Kernel::Paired => paired_loop!("ldp", "stp", src, dst, blocks),
            Kernel::StoreHint => paired_loop!("ldp", "stnp", src, dst, blocks),
            Kernel::LoadStoreHint => paired_loop!("ldnp", "stnp", src, dst, blocks),
        }
    }
    let end = prefix + bulk;
    // SAFETY: final disjoint in-bounds suffix, possibly empty.
    unsafe {
        std::ptr::copy_nonoverlapping(src.add(end), dst.add(end), length - end);
    }
}

#[test]
fn kernels_cover_unaligned_sources_destinations_and_tails() {
    for kernel in Kernel::ALL {
        for length in [
            0, 1, 15, 16, 31, 127, 128, 129, 255, 256, 257, 4095, 4096, 131073,
        ] {
            let source: Vec<u8> = (0..length + 32)
                .map(|i| ((i * 19 + i / 251) % 251) as u8)
                .collect();
            for source_offset in [0, 1, 7, 15, 31] {
                for target_offset in [0, 1, 7, 15, 31] {
                    let mut target = vec![MaybeUninit::new(0xa5u8); length + 64];
                    copy(
                        &source[source_offset..source_offset + length],
                        &mut target[target_offset..target_offset + length],
                        kernel,
                    );
                    // SAFETY: guards were initialized and copy initialized its entire slice.
                    let bytes = unsafe {
                        std::slice::from_raw_parts(target.as_ptr().cast::<u8>(), target.len())
                    };
                    assert_eq!(
                        &bytes[target_offset..target_offset + length],
                        &source[source_offset..source_offset + length]
                    );
                    assert!(
                        bytes[..target_offset]
                            .iter()
                            .chain(&bytes[target_offset + length..])
                            .all(|b| *b == 0xa5)
                    );
                }
            }
        }
    }
}

#[cfg(target_os = "linux")]
#[test]
fn kernels_do_not_access_guard_pages() {
    // Separate mappings with an accessible middle page. Place each tested range
    // both at the start and end; guard pages catch under/over-read as well as write.
    struct Guard {
        base: *mut libc::c_void,
        page: usize,
    }
    impl Guard {
        fn new() -> Self {
            // SAFETY: map owned anonymous pages, enable exactly the middle page.
            unsafe {
                let page = libc::sysconf(libc::_SC_PAGESIZE) as usize;
                assert!(page >= 4096);
                let base = libc::mmap(
                    std::ptr::null_mut(),
                    3 * page,
                    libc::PROT_NONE,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                    -1,
                    0,
                );
                assert_ne!(base, libc::MAP_FAILED);
                assert_eq!(
                    libc::mprotect(
                        base.cast::<u8>().add(page).cast(),
                        page,
                        libc::PROT_READ | libc::PROT_WRITE
                    ),
                    0
                );
                Self { base, page }
            }
        }
        fn bytes(&mut self) -> &mut [MaybeUninit<u8>] {
            // SAFETY: the middle page is private, live and exclusively borrowed.
            unsafe {
                std::slice::from_raw_parts_mut(
                    self.base.cast::<MaybeUninit<u8>>().add(self.page),
                    self.page,
                )
            }
        }
    }
    impl Drop for Guard {
        fn drop(&mut self) {
            // SAFETY: this owner created and still owns the whole mapping.
            assert_eq!(unsafe { libc::munmap(self.base, 3 * self.page) }, 0);
        }
    }
    let (mut source, mut target) = (Guard::new(), Guard::new());
    let page = source.page;
    source.bytes().fill(MaybeUninit::new(0x39));
    for kernel in Kernel::ALL {
        for length in [1, 15, 127, 128, 129, 255, 257, page - 1, page] {
            for src_start in [0, page - length] {
                for dst_start in [0, page - length] {
                    // SAFETY: the whole source page was initialized above.
                    let src = unsafe {
                        std::slice::from_raw_parts(
                            source.bytes().as_ptr().cast::<u8>().add(src_start),
                            length,
                        )
                    };
                    let dst = &mut target.bytes()[dst_start..dst_start + length];
                    copy(src, dst, kernel);
                    assert!(dst.iter().all(|b| unsafe { b.assume_init() } == 0x39));
                }
            }
        }
    }
}
