// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

//! Stable column storage, separate from batch state and exclusive write grants.
use crate::{Result, trace};
use std::{
    cell::UnsafeCell,
    mem::{ManuallyDrop, MaybeUninit},
    ops::Deref,
    ptr::NonNull,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

/// Cloning this owner keeps only one column alive. It grants no byte access.
pub(crate) struct Allocation {
    bytes: UnsafeCell<Vec<MaybeUninit<u8>>>,
    pointer: NonNull<u8>,
    length: usize,
    trace_release: AtomicBool,
}

// SAFETY: the Vec's metadata and address never change while an owner exists.
// Byte access requires an exclusive WriteGrant or an initialized OutputColumn;
// Allocation exposes only raw pointers, never a safe shared/mutable byte view.
// Drop runs only after the last allocation/registration/output owner disappears.
unsafe impl Send for Allocation {}
unsafe impl Sync for Allocation {}

impl Allocation {
    pub(crate) fn new(length: usize) -> Result<Arc<Self>> {
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(length)
            .map_err(|e| format!("output allocation failed: {e}"))?;
        // SAFETY: MaybeUninit permits uninitialized bytes. Publication remains
        // gated on every exclusive writer completing and draining its work.
        unsafe {
            bytes.set_len(length);
        }
        Ok(Self::from_storage(bytes))
    }

    fn from_storage(mut bytes: Vec<MaybeUninit<u8>>) -> Arc<Self> {
        Arc::new(Self {
            pointer: NonNull::new(bytes.as_mut_ptr().cast()).unwrap(),
            length: bytes.len(),
            bytes: UnsafeCell::new(bytes),
            trace_release: AtomicBool::new(false),
        })
    }

    pub(crate) fn address(&self) -> *mut u8 {
        self.pointer.as_ptr()
    }
    pub(crate) fn len(&self) -> usize {
        self.length
    }
}

impl Drop for Allocation {
    fn drop(&mut self) {
        // Trace actual deallocation, not a Python owner's reference decrement.
        // A retained registration may postpone the final release to its owner.
        let span = self
            .trace_release
            .load(Ordering::Relaxed)
            .then(|| trace::Span::new("ffi.output_release", self.length as u64));
        drop(std::mem::take(self.bytes.get_mut()));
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
            allocation: Allocation::from_storage(storage),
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
