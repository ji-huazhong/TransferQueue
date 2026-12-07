// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

//! Stable column storage, separate from batch state and exclusive write grants.
use crate::{Result, buffers::BufferPool, trace};
use std::{
    cell::UnsafeCell,
    mem::{ManuallyDrop, MaybeUninit},
    ops::Deref,
    ptr::NonNull,
    sync::{
        Arc, OnceLock, Weak,
        atomic::{AtomicBool, Ordering},
    },
};

/// Cloning this owner keeps only one column alive. It grants no byte access.
pub(crate) struct Allocation {
    bytes: UnsafeCell<Vec<MaybeUninit<u8>>>,
    pointer: NonNull<u8>,
    length: usize,
    trace_release: AtomicBool,
    pool: Option<Weak<BufferPool>>,
    reclaim: OnceLock<Weak<crate::copy_executor::CopyExecutor>>,
}

// SAFETY: the Vec's metadata and address never change while an owner exists.
// Byte access requires an exclusive WriteGrant or an initialized OutputColumn;
// Allocation exposes only raw pointers, never a safe shared/mutable byte view.
// Drop runs only after the last allocation/registration/output owner disappears.
unsafe impl Send for Allocation {}
unsafe impl Sync for Allocation {}

impl Allocation {
    pub(crate) fn column(length: usize, pool: Option<&Arc<BufferPool>>) -> Result<Arc<Self>> {
        let page = usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).unwrap_or(1);
        if !page.is_power_of_two()
            || length < page
            || pool.is_some_and(|pool| length <= pool.max_bytes)
        {
            return Self::new(length, pool);
        }
        let capacity = length.checked_add(page - 1).ok_or("output size overflow")?;
        let mut allocation = Self::new(capacity, None)?;
        let column = Arc::get_mut(&mut allocation).unwrap();
        let offset = column.pointer.as_ptr().align_offset(page);
        // Align uncached columns so page-sized row writes do not share a
        // boundary page. Padding covers the offset; no grant exists yet.
        // Keep the original Vec for its matching deallocation.
        column.pointer = unsafe { NonNull::new_unchecked(column.pointer.as_ptr().add(offset)) };
        column.length = length;
        if trace::enabled() {
            trace::record(
                "output.column_alignment",
                trace::now(),
                0,
                length as u64,
                0,
                [page as u64, offset as u64, (capacity - length) as u64, 0],
            );
        }
        Ok(allocation)
    }

    pub(crate) fn new(length: usize, pool: Option<&Arc<BufferPool>>) -> Result<Arc<Self>> {
        let mut bytes = pool.map_or_else(Vec::new, |pool| pool.take(length));
        bytes
            .try_reserve_exact(length)
            .map_err(|e| format!("output allocation failed: {e}"))?;
        let mut bytes = ManuallyDrop::new(bytes);
        // SAFETY: u8 and MaybeUninit<u8> share a layout. Cached buffers have
        // length zero; no previous bytes are published before every writer drains.
        let storage =
            unsafe { Vec::from_raw_parts(bytes.as_mut_ptr().cast(), length, bytes.capacity()) };
        // An allocation larger than the entire cache cannot ever be recycled.
        let pool = pool.filter(|pool| storage.capacity() <= pool.max_bytes);
        Ok(Self::from_storage(storage, pool.map(Arc::downgrade)))
    }

    fn from_storage(mut bytes: Vec<MaybeUninit<u8>>, pool: Option<Weak<BufferPool>>) -> Arc<Self> {
        Arc::new(Self {
            pointer: NonNull::new(bytes.as_mut_ptr().cast()).unwrap(),
            length: bytes.len(),
            bytes: UnsafeCell::new(bytes),
            trace_release: AtomicBool::new(false),
            pool,
            reclaim: OnceLock::new(),
        })
    }

    pub(crate) fn address(&self) -> *mut u8 {
        self.pointer.as_ptr()
    }
    pub(crate) fn len(&self) -> usize {
        self.length
    }

    pub(crate) fn reclaim_with(&self, copies: &Arc<crate::copy_executor::CopyExecutor>) {
        let _ = self.reclaim.set(Arc::downgrade(copies));
    }
}

impl Drop for Allocation {
    fn drop(&mut self) {
        // Trace the last owner's release, including cache return/deallocation.
        // A retained registration may postpone it beyond Python's final reference.
        let span = self
            .trace_release
            .load(Ordering::Relaxed)
            .then(|| trace::Span::new("ffi.output_release", self.length as u64));
        let mut bytes = std::mem::take(self.bytes.get_mut());
        if let Some(pool) = self.pool.as_ref().and_then(Weak::upgrade) {
            let mut bytes = ManuallyDrop::new(bytes);
            // SAFETY: the last owner has drained all writers and registrations.
            // A zero-length Vec exposes no bytes, even after a failed receive.
            pool.recycle(unsafe {
                Vec::from_raw_parts(bytes.as_mut_ptr().cast(), 0, bytes.capacity())
            });
        } else {
            if let Some(copies) = self.reclaim.get().and_then(Weak::upgrade) {
                copies.discard_pages(&mut bytes);
            }
            drop(bytes);
        }
        if let Some(span) = span {
            span.finish(0);
        }
    }
}

/// One initialized result. Not Clone: Python takes this owner into its capsule;
/// no Rust byte view may survive that handoff or coexist with Python mutation.
pub(crate) struct OutputColumn {
    allocation: Arc<Allocation>,
}

impl OutputColumn {
    /// # Safety
    /// Every byte must be initialized and all writers/DMA must have drained.
    /// Remaining allocation owners grant lifetime only, never further writes.
    pub(crate) unsafe fn initialized(allocation: Arc<Allocation>) -> Self {
        Self { allocation }
    }

    pub(crate) fn trace_release(&self) {
        self.allocation.trace_release.store(true, Ordering::Relaxed);
    }
}

impl From<Vec<u8>> for OutputColumn {
    fn from(bytes: Vec<u8>) -> Self {
        let mut bytes = ManuallyDrop::new(bytes);
        // SAFETY: u8 and MaybeUninit<u8> have identical layout. Transfer the
        // original initialized Vec, including its capacity, without a copy.
        let storage = unsafe {
            Vec::from_raw_parts(bytes.as_mut_ptr().cast(), bytes.len(), bytes.capacity())
        };
        Self {
            allocation: Allocation::from_storage(storage, None),
        }
    }
}

impl Deref for OutputColumn {
    type Target = [u8];
    fn deref(&self) -> &Self::Target {
        // SAFETY: construction requires complete initialization and no writers.
        // The capsule owns OutputColumn after publication; it exposes no method
        // to read this slice while external Python aliases can mutate the bytes.
        unsafe { std::slice::from_raw_parts(self.allocation.address(), self.allocation.len()) }
    }
}

#[cfg(test)]
impl std::fmt::Debug for OutputColumn {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.deref().fmt(f)
    }
}

#[cfg(test)]
impl PartialEq<Vec<u8>> for OutputColumn {
    fn eq(&self, other: &Vec<u8>) -> bool {
        self.deref() == other
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aligned_columns_preserve_logical_bytes_and_original_allocation_owner() {
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
        let pool = Arc::new(BufferPool::new("test.pool", page));
        for length in [page + 1, 3 * page, 3 * page + 17] {
            let allocation = Allocation::column(length, Some(&pool)).unwrap();
            assert_eq!(allocation.address() as usize % page, 0);
            assert_eq!(allocation.len(), length);
            assert!(allocation.pool.is_none());
            let storage = unsafe { &*allocation.bytes.get() };
            let offset = allocation.address() as usize - storage.as_ptr() as usize;
            assert!(offset < page && offset + length <= storage.len());
            unsafe { allocation.address().write_bytes(71, length) };
            let retained = Arc::clone(&allocation);
            let weak = Arc::downgrade(&retained);
            let output = unsafe { OutputColumn::initialized(allocation) };
            assert_eq!(output.len(), length);
            assert!(output.iter().all(|&byte| byte == 71));
            drop(output);
            assert!(weak.upgrade().is_some());
            drop(retained);
            assert!(weak.upgrade().is_none());
        }
        let cached = Allocation::column(page, Some(&pool)).unwrap();
        let address = cached.address();
        drop(cached);
        let reused = pool.take(page);
        assert_eq!(reused.as_ptr(), address);
    }

    #[test]
    fn receive_storage_is_reused_only_after_the_last_owner_releases_it() {
        let pool = Arc::new(BufferPool::new("test.pool", 128));
        let allocation = Allocation::new(128, Some(&pool)).unwrap();
        let address = allocation.address();
        // Simulate a failed receive: uninitialized bytes must never become a
        // safe slice merely because its private allocation is recycled.
        let retained = Arc::clone(&allocation);
        drop(allocation);
        let other = pool.take(128);
        assert_ne!(other.as_ptr(), address);
        drop(retained);
        let reused = pool.take(128);
        assert_eq!(reused.as_ptr(), address);
        assert!(reused.is_empty());
        assert_eq!(reused.capacity(), 128);
    }

    #[test]
    fn initialized_vec_keeps_address_capacity_and_zero_length_layout() {
        for length in [0, 1, 63] {
            let mut bytes = Vec::with_capacity(128);
            bytes.extend((0..length).map(|i| i as u8));
            let address = bytes.as_ptr();
            let column = OutputColumn::from(bytes);
            assert_eq!(column.as_ptr(), address);
            assert_eq!(column.len(), length);
            assert_eq!(column, (0..length).map(|i| i as u8).collect::<Vec<_>>());
            assert_eq!(unsafe { &*column.allocation.bytes.get() }.capacity(), 128);
        }
    }

    #[test]
    fn allocation_survives_result_until_last_registration_owner_drops() {
        let column = OutputColumn::from(vec![1, 4, 9]);
        let registration = Arc::clone(&column.allocation);
        let weak = Arc::downgrade(&registration);
        let address = column.as_ptr() as usize;
        drop(column);
        assert!(weak.upgrade().is_some());
        std::thread::spawn(move || {
            assert_eq!(registration.address() as usize, address);
            // No writes occurred after the initialized result was dropped.
            assert_eq!(
                unsafe { std::slice::from_raw_parts(registration.address(), 3) },
                &[1, 4, 9]
            );
            drop(registration);
        })
        .join()
        .unwrap();
        assert!(weak.upgrade().is_none());
    }
}
