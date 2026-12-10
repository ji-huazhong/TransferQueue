// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

use std::{
    collections::BTreeMap,
    ops::{Deref, Range},
    sync::{Arc, Mutex},
};

/// Outbound bytes are exclusively owned or immutable snapshot/storage ranges.
/// A view pins the original allocation through transport completion/teardown.
pub enum Frame {
    Owned(Vec<u8>),
    Shared {
        owner: Arc<Vec<u8>>,
        range: Range<usize>,
        registration_end: Option<usize>,
    },
}

impl From<Vec<u8>> for Frame {
    fn from(bytes: Vec<u8>) -> Self {
        Self::Owned(bytes)
    }
}

impl AsRef<[u8]> for Frame {
    fn as_ref(&self) -> &[u8] {
        match self {
            Self::Owned(bytes) => bytes,
            Self::Shared { owner, range, .. } => &owner[range.clone()],
        }
    }
}

impl Deref for Frame {
    type Target = [u8];
    fn deref(&self) -> &Self::Target {
        self.as_ref()
    }
}

impl Frame {
    pub fn shared(owner: Arc<Vec<u8>>, range: Range<usize>) -> Self {
        Self::Shared {
            owner,
            range,
            registration_end: None,
        }
    }

    /// Only the final view may map spare capacity already charged at admission.
    /// Earlier shards keep disjoint ranges; no spare byte becomes sendable.
    pub(crate) fn register_spare(&mut self, reserved_capacity: usize) -> crate::Result<()> {
        let Self::Shared {
            owner,
            range,
            registration_end,
        } = self
        else {
            return Err("registration padding requires a shared snapshot".into());
        };
        if range.is_empty() || range.end != owner.len() || owner.capacity() > reserved_capacity {
            return Err("registration padding exceeds admitted snapshot".into());
        }
        *registration_end = Some(owner.capacity());
        Ok(())
    }

    /// Split one initialized snapshot without another payload copy. Empty
    /// columns never keep an otherwise unused allocation alive.
    pub fn split_payload(bytes: Vec<u8>, lengths: &[usize]) -> crate::Result<Vec<Self>> {
        let total = lengths
            .iter()
            .try_fold(0usize, |n, length| n.checked_add(*length))
            .ok_or("snapshot length overflow")?;
        if total != bytes.len() {
            return Err("snapshot lengths do not cover allocation".into());
        }
        let owner = Arc::new(bytes);
        let mut offset = 0;
        Ok(lengths
            .iter()
            .map(|&length| {
                let range = offset..offset + length;
                offset += length;
                if length == 0 {
                    Self::Owned(vec![])
                } else {
                    Self::shared(Arc::clone(&owner), range)
                }
            })
            .collect())
    }

    /// Preserve an immutable receive slab instead of copying its column range.
    pub fn into_shared(self) -> (Arc<Vec<u8>>, Range<usize>) {
        match self {
            Self::Owned(bytes) => {
                let range = 0..bytes.len();
                (Arc::new(bytes), range)
            }
            Self::Shared { owner, range, .. } => (owner, range),
        }
    }

    /// Python callbacks receive private writable data, never a storage alias.
    pub fn into_owned(self) -> Vec<u8> {
        match self {
            Self::Owned(bytes) => bytes,
            Self::Shared { owner, range, .. } => owner[range].to_vec(),
        }
    }

    #[cfg(any(feature = "ucx", test))]
    pub fn recycle(self, pool: &BufferPool) {
        match self {
            Self::Owned(bytes) => pool.recycle(bytes),
            Self::Shared { owner, .. } => {
                // Only the final frame/registration/storage owner may reclaim
                // the entire allocation. Callers have drained transport first.
                if let Ok(bytes) = Arc::try_unwrap(owner) {
                    pool.recycle(bytes);
                }
            }
        }
    }
}

#[derive(Default)]
struct Idle {
    by_capacity: BTreeMap<usize, Vec<Vec<u8>>>,
    bytes: usize,
    entries: usize,
    closed: bool,
    reserved: usize,
}

/// Persistent transport windows share the idle-buffer budget. Their reservation
/// ends only after the owner drains DMA, unmaps and frees the window.
#[cfg(any(feature = "ucx", test))]
pub(crate) struct CacheReservation {
    pool: Arc<BufferPool>,
    bytes: usize,
}

#[cfg(any(feature = "ucx", test))]
impl Drop for CacheReservation {
    fn drop(&mut self) {
        if self.pool.pid == std::process::id() {
            self.pool.idle.lock().unwrap().reserved -= self.bytes;
        }
    }
}

impl Idle {
    fn remove(&mut self, capacity: usize) -> Vec<u8> {
        let bucket = self.by_capacity.get_mut(&capacity).unwrap();
        let bytes = bucket.pop().unwrap();
        if bucket.is_empty() {
            self.by_capacity.remove(&capacity);
        }
        self.bytes -= capacity;
        self.entries -= 1;
        bytes
    }
}

const MAX_IDLE_BUFFERS: usize = 4096;

pub struct BufferPool {
    pid: u32,
    idle: Mutex<Idle>,
    pub(crate) max_bytes: usize,
    trace_stage: &'static str,
}

impl Default for BufferPool {
    fn default() -> Self {
        Self::new("storage.buffer_pool", 16 * 1024 * 1024)
    }
}

impl BufferPool {
    fn allocate(length: usize) -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.reserve_exact(length);
        // Snapshots can register spare capacity as well as payload. Advise the
        // whole private allocation before either copying or registration faults it.
        #[cfg(any(feature = "ucx", test))]
        crate::copy_executor::page_copy::advise_hugepages(bytes.spare_capacity_mut());
        bytes
    }

    pub fn new(trace_stage: &'static str, max_bytes: usize) -> Self {
        Self {
            pid: std::process::id(),
            idle: Mutex::new(Idle::default()),
            max_bytes,
            trace_stage,
        }
    }

    pub fn take(&self, length: usize) -> Vec<u8> {
        let mut bytes = self.take_initialized(length);
        bytes.clear();
        bytes
    }

    /// Retain the initialized prefix for private overwrite copies. Ordinary
    /// consumers use take(), which never exposes bytes from a previous request.
    pub(crate) fn take_initialized(&self, length: usize) -> Vec<u8> {
        self.take_matching(length, length.saturating_mul(2))
    }

    /// Charge a nearby cached allocation before borrowing it. The hint may
    /// race another borrower; take_reserved still enforces the charged capacity.
    pub(crate) fn reservation_capacity(&self, length: usize, budget: usize) -> usize {
        let limit = budget.min(self.max_bytes);
        let capacity = length
            .checked_next_power_of_two()
            .filter(|&capacity| capacity <= limit)
            .unwrap_or(length);
        if capacity > limit {
            return capacity;
        }
        self.idle
            .lock()
            .unwrap()
            .by_capacity
            .range(capacity..=capacity.saturating_mul(2).min(limit))
            .next()
            .map_or(capacity, |(&cached, _)| cached)
    }

    /// A caller charging capacity to its admission budget cannot reuse a larger
    /// allocation, even when its logical payload would fit that allocation.
    pub(crate) fn take_reserved(&self, capacity: usize) -> Vec<u8> {
        self.take_matching(capacity, capacity)
    }

    fn take_matching(&self, length: usize, largest: usize) -> Vec<u8> {
        let trace = crate::trace::Span::new(self.trace_stage, length as u64);
        if length == 0 || length > self.max_bytes {
            let result = Self::allocate(length);
            trace.finish(1);
            return result;
        }
        let mut idle = self.idle.lock().unwrap();
        let best = idle
            .by_capacity
            .range(length..=largest)
            .next()
            .map(|(&capacity, _)| capacity);
        if let Some(capacity) = best {
            let mut result = idle.remove(capacity);
            result.truncate(length);
            trace.finish(0);
            return result;
        }
        // Shrink only when an actual smaller request needs cache space. A late
        // small return must not evict buffers useful to the next larger request.
        let discarded = if idle.entries >= MAX_IDLE_BUFFERS
            || length > self.max_bytes - idle.reserved - idle.bytes
        {
            idle.by_capacity
                .last_key_value()
                .map(|(&capacity, _)| capacity)
                .filter(|&capacity| capacity > largest)
                .map(|capacity| idle.remove(capacity))
        } else {
            None
        };
        drop(idle);
        drop(discarded);
        let result = Self::allocate(length);
        trace.finish(1); // 0=pool hit, 1=allocation miss (not a request failure)
        result
    }

    #[cfg(any(feature = "ucx", test))]
    pub(crate) fn reserve(self: &Arc<Self>, bytes: usize) -> Option<CacheReservation> {
        if bytes == 0 || self.pid != std::process::id() {
            return None;
        }
        let mut idle = self.idle.lock().unwrap();
        if idle.closed || bytes > self.max_bytes - idle.reserved {
            return None;
        }
        idle.reserved += bytes;
        let mut discarded = vec![];
        while idle.bytes > self.max_bytes - idle.reserved {
            let capacity = *idle.by_capacity.last_key_value().unwrap().0;
            discarded.push(idle.remove(capacity));
        }
        drop(idle);
        drop(discarded);
        Some(CacheReservation {
            pool: Arc::clone(self),
            bytes,
        })
    }

    pub fn recycle(&self, bytes: Vec<u8>) {
        let capacity = bytes.capacity();
        if self.pid != std::process::id() || capacity == 0 || capacity > self.max_bytes {
            return;
        }
        let mut idle = self.idle.lock().unwrap();
        if idle.closed {
            return;
        }
        let mut discarded = vec![];
        let limit = self.max_bytes - idle.reserved;
        while idle.entries >= MAX_IDLE_BUFFERS || capacity > limit - idle.bytes {
            // Growing requests cannot reuse smaller cached allocations. Keep
            // the larger returned buffer instead of repeatedly allocating it;
            // equal-sized returns still preserve existing cached addresses.
            let Some((&smallest, _)) = idle.by_capacity.first_key_value() else {
                break;
            };
            if smallest >= capacity {
                break;
            }
            discarded.push(idle.remove(smallest));
        }
        if idle.entries < MAX_IDLE_BUFFERS && capacity <= limit - idle.bytes {
            idle.bytes += capacity;
            idle.entries += 1;
            idle.by_capacity.entry(capacity).or_default().push(bytes);
        }
        // UCX allocation hooks can deregister during free. Never do that while
        // holding the shared cache lock, including capacity-pressure evictions.
        drop(idle);
        drop(discarded);
    }

    pub fn close(&self) {
        let mut idle = self.idle.lock().unwrap();
        let reserved = idle.reserved;
        let discarded = std::mem::replace(
            &mut *idle,
            Idle {
                closed: true,
                reserved,
                ..Default::default()
            },
        );
        drop(idle);
        drop(discarded);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snapshot_registration_padding_requires_final_range_and_capacity_credit() {
        let mut bytes = Vec::with_capacity(64);
        bytes.extend(0..24);
        let mut frames = Frame::split_payload(bytes, &[8, 16, 0]).unwrap();
        assert!(frames[0].register_spare(64).is_err());
        assert!(frames[2].register_spare(64).is_err());
        assert!(frames[1].register_spare(63).is_err());
        frames[1].register_spare(64).unwrap();
        let Frame::Shared {
            owner,
            range,
            registration_end,
        } = &frames[1]
        else {
            panic!("expected shared snapshot");
        };
        assert_eq!(*registration_end, Some(64));
        assert_eq!(range, &(8..24));
        assert_eq!(owner.len(), 24);
        assert_eq!(frames[1].as_ref(), &(8..24).collect::<Vec<_>>());
        assert!(
            Frame::shared(Arc::clone(owner), 24..24)
                .register_spare(64)
                .is_err()
        );
        assert!(Frame::Owned(vec![1]).register_spare(64).is_err());
    }

    #[test]
    fn registered_windows_share_cache_credit_and_survive_pool_close() {
        let pool = Arc::new(BufferPool::new("test.pool", 128));
        pool.recycle(Vec::with_capacity(96));
        let first = pool.reserve(80).unwrap();
        assert_eq!(pool.idle.lock().unwrap().bytes, 0);
        assert!(pool.reserve(49).is_none());
        pool.recycle(Vec::with_capacity(64));
        assert_eq!(pool.idle.lock().unwrap().bytes, 0);
        pool.recycle(Vec::with_capacity(48));
        assert_eq!(pool.idle.lock().unwrap().bytes, 48);
        let second = pool.reserve(48).unwrap();
        assert_eq!(pool.idle.lock().unwrap().bytes, 0);
        drop(first);
        assert_eq!(pool.idle.lock().unwrap().reserved, 48);
        pool.close();
        assert!(pool.reserve(1).is_none());
        drop(second);
        assert_eq!(pool.idle.lock().unwrap().reserved, 0);
    }

    #[test]
    fn snapshot_ranges_recycle_only_after_the_last_alias_is_released() {
        let pool = BufferPool::new("test.pool", 64);
        let mut frames = Frame::split_payload((0..16).collect(), &[4, 0, 12]).unwrap();
        assert_eq!(frames[0].as_ref(), &[0, 1, 2, 3]);
        assert_eq!(frames[2].as_ref(), &(4..16).collect::<Vec<_>>());
        assert!(matches!(frames[1], Frame::Owned(_)));
        let (owner, _) = frames.remove(0).into_shared();
        let pointer = owner.as_ptr();
        for frame in frames {
            frame.recycle(&pool);
        }
        assert_eq!(pool.idle.lock().unwrap().entries, 0);
        Frame::shared(owner, 0..4).recycle(&pool);
        assert_eq!(pool.idle.lock().unwrap().entries, 1);
        let reused = pool.take(16);
        assert_eq!(reused.as_ptr(), pointer);
        assert!(reused.is_empty());
        assert!(Frame::split_payload(vec![0; 4], &[3]).is_err());
        assert!(Frame::split_payload(vec![], &[usize::MAX, 1]).is_err());
    }

    #[test]
    fn reuses_exclusively_and_returns_no_previous_bytes() {
        let buffers = BufferPool::default();
        let original = vec![37; 1024];
        let address = original.as_ptr();
        buffers.recycle(original);
        let held = buffers.take(800);
        assert_eq!(held.as_ptr(), address);
        assert!(held.is_empty());
        let concurrent = buffers.take(800);
        assert_ne!(concurrent.as_ptr(), held.as_ptr());
        assert_eq!(buffers.idle.lock().unwrap().entries, 0);
    }

    #[test]
    fn private_overwrites_retain_only_the_initialized_prefix() {
        let buffers = BufferPool::new("test.pool", 4096);
        let mut original = Vec::with_capacity(1024);
        original.extend_from_slice(&[37; 700]);
        let address = original.as_ptr();
        buffers.recycle(original);
        let initialized = buffers.take_initialized(800);
        assert_eq!(initialized.as_ptr(), address);
        assert_eq!(initialized, [37; 700]);
        assert!(buffers.take_initialized(800).is_empty());
        buffers.recycle(initialized);
        let shorter = buffers.take_initialized(600);
        assert_eq!(shorter.len(), 600);
        buffers.recycle(shorter);
        assert!(buffers.take(600).is_empty());
    }

    #[test]
    fn reserved_capacity_reuses_variable_lengths_without_exceeding_credit() {
        let pool = BufferPool::new("test.pool", 256);
        pool.recycle(vec![9; 128]);
        let mut bytes = pool.take_reserved(64);
        assert_eq!(bytes.capacity(), 64);
        assert!(bytes.is_empty());
        let address = bytes.as_ptr();
        for length in [33, 61, 47, 64] {
            bytes.resize(length, 7);
            pool.recycle(bytes);
            bytes = pool.take_reserved(64);
            assert_eq!(bytes.as_ptr(), address);
            assert_eq!(bytes.capacity(), 64);
            assert_eq!(bytes.len(), length);
        }
        pool.recycle(bytes);
        assert_eq!(pool.idle.lock().unwrap().bytes, 192);
        let narrower = pool.take_reserved(32);
        assert_eq!(narrower.capacity(), 32);
        assert!(narrower.is_empty());
    }

    #[test]
    fn reserved_capacity_reuses_nearby_buffers_with_bounded_spare_space() {
        let pool = BufferPool::new("test.pool", 256);
        let original = vec![7; 64];
        let address = original.as_ptr();
        pool.recycle(original);
        assert_eq!(pool.reservation_capacity(20, 128), 64);
        assert_eq!(pool.reservation_capacity(20, 48), 32);
        assert_eq!(pool.reservation_capacity(8, 128), 8);
        let reused = pool.take_reserved(pool.reservation_capacity(20, 128));
        assert_eq!(reused.as_ptr(), address);
        assert_eq!(reused, vec![7; 64]);
        pool.recycle(reused);
        assert_eq!(pool.reservation_capacity(0, 128), 1);
        assert_eq!(pool.reservation_capacity(257, 512), 257);
        assert_eq!(
            pool.reservation_capacity(usize::MAX, usize::MAX),
            usize::MAX
        );
    }

    #[test]
    fn a_stolen_capacity_hint_cannot_enlarge_the_charged_allocation() {
        let pool = BufferPool::new("test.pool", 256);
        pool.recycle(vec![7; 64]);
        let capacity = pool.reservation_capacity(20, 128);
        let held = pool.take_reserved(capacity);
        pool.recycle(vec![9; 128]);
        let replacement = pool.take_reserved(capacity);
        assert_eq!(replacement.capacity(), 64);
        assert!(replacement.is_empty());
        assert_ne!(replacement.as_ptr(), held.as_ptr());
        assert_eq!(pool.take_reserved(128), vec![9; 128]);
    }

    #[test]
    fn selects_smallest_fit_without_retaining_large_buffers_for_tiny_reads() {
        let buffers = BufferPool::default();
        buffers.recycle(vec![0; 4096]);
        buffers.recycle(vec![0; 1024]);
        assert_eq!(buffers.take(700).capacity(), 1024);
        assert_eq!(buffers.take(128).capacity(), 128);
        assert_eq!(buffers.take(3000).capacity(), 4096);
    }

    #[test]
    fn bounds_idle_capacity_even_when_lengths_are_empty() {
        let buffers = BufferPool::default();
        for _ in 0..40 {
            buffers.recycle(Vec::with_capacity(1024 * 1024));
        }
        buffers.recycle(Vec::with_capacity(32 * 1024 * 1024));
        buffers.recycle(Vec::new());
        let idle = buffers.idle.lock().unwrap();
        assert_eq!(idle.entries, 16);
        assert_eq!(idle.bytes, 16 * 1024 * 1024);
    }

    #[test]
    fn bounds_small_buffer_count_under_concurrent_returns() {
        let buffers = BufferPool::default();
        std::thread::scope(|scope| {
            for _ in 0..8 {
                let buffers = &buffers;
                scope.spawn(move || {
                    for _ in 0..1000 {
                        buffers.recycle(vec![0; 1024]);
                    }
                });
            }
        });
        assert_eq!(buffers.idle.lock().unwrap().entries, 4096);
    }

    #[test]
    fn configured_budget_and_workload_size_changes_release_incompatible_cache() {
        let buffers = BufferPool::new("test.pool", 4096);
        for _ in 0..4 {
            buffers.recycle(Vec::with_capacity(1024));
        }
        let large = Vec::with_capacity(4096);
        let address = large.as_ptr();
        buffers.recycle(large);
        assert_eq!(buffers.idle.lock().unwrap().bytes, 4096);
        let reused = buffers.take(4096);
        assert_eq!(reused.as_ptr(), address);
        assert_eq!(buffers.idle.lock().unwrap().bytes, 0);
        buffers.recycle(reused);
        buffers.recycle(Vec::with_capacity(128));
        assert_eq!(buffers.idle.lock().unwrap().bytes, 4096);
        let reused = buffers.take(4096);
        assert_eq!(reused.as_ptr(), address);
        buffers.recycle(reused);
        let smaller = buffers.take(128);
        assert_eq!(smaller.capacity(), 128);
        assert_eq!(buffers.idle.lock().unwrap().bytes, 0);
        let address = smaller.as_ptr();
        buffers.recycle(smaller);
        assert_eq!(buffers.idle.lock().unwrap().bytes, 128);
        let reused = buffers.take(128);
        assert_eq!(reused.as_ptr(), address);
        buffers.recycle(reused);
        buffers.close();
        assert_eq!(buffers.idle.lock().unwrap().entries, 0);
        let disabled = BufferPool::new("test.pool", 0);
        disabled.recycle(Vec::with_capacity(128));
        assert_eq!(disabled.idle.lock().unwrap().bytes, 0);
    }

    #[test]
    fn smaller_requests_can_replace_oversized_entries_when_the_entry_limit_is_full() {
        let buffers = BufferPool::new("test.pool", 1024 * 1024);
        for _ in 0..4096 {
            buffers.recycle(Vec::with_capacity(128));
        }
        let smaller = buffers.take(8);
        let address = smaller.as_ptr();
        assert_eq!(buffers.idle.lock().unwrap().entries, 4095);
        buffers.recycle(smaller);
        let reused = buffers.take(8);
        assert_eq!(reused.as_ptr(), address);
        assert_eq!(buffers.idle.lock().unwrap().entries, 4095);
        assert_eq!(buffers.idle.lock().unwrap().bytes, 4095 * 128);
    }

    #[test]
    fn growing_requests_replace_undersized_cached_allocations() {
        let buffers = BufferPool::new("test.pool", 128);
        buffers.recycle(vec![0; 64]);
        buffers.recycle(vec![0; 64]);
        for length in [65, 73, 87, 101, 119] {
            let mut next = buffers.take(length);
            next.resize(length, 37);
            let address = next.as_ptr();
            buffers.recycle(next);
            {
                let idle = buffers.idle.lock().unwrap();
                assert!(idle.bytes <= 128);
                assert!(idle.by_capacity.range(length..).next().is_some());
            }
            let reused = buffers.take_initialized(length);
            assert_eq!(reused.as_ptr(), address);
            assert_eq!(reused, vec![37; length]);
            buffers.recycle(reused);
        }
    }

    #[test]
    fn closed_and_inherited_pools_discard_late_returns() {
        let mut buffers = BufferPool::new("test.pool", 1024);
        let held = buffers.take(1024);
        buffers.close();
        buffers.recycle(held);
        assert_eq!(buffers.idle.lock().unwrap().bytes, 0);
        buffers.pid = buffers.pid.wrapping_add(1);
        // Holding the inherited lock would deadlock an unguarded return.
        let _lock = buffers.idle.lock().unwrap();
        buffers.recycle(Vec::with_capacity(1024));
    }
}
