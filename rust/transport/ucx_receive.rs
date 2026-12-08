// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

//! Receive into spare capacity; publish bytes only after exact-length completion.
use super::*;
use std::time::Instant;

/// One connection reuses this registration only between completed transfers.
/// The original cache budget covers the allocation for its entire lifetime.
pub(super) struct CachedWindow {
    // Field order releases registered storage before returning cache credit.
    pub(super) region: registered::RegisteredRegion<'static>,
    reservation: Option<crate::buffers::CacheReservation>,
    bytes: usize,
    pub(super) slots: usize,
}

impl CachedWindow {
    pub(super) fn new(
        channel: &Arc<Channel>,
        pool: &Arc<BufferPool>,
        length: usize,
        maximum_slots: usize,
    ) -> Result<Option<Self>> {
        let Some((slots, size, reservation)) = (1..=maximum_slots).rev().find_map(|slots| {
            let size = length.checked_mul(slots)?;
            Some((slots, size, pool.reserve(size)?))
        }) else {
            return Ok(None);
        };
        let bytes = Arc::new(crate::copy_executor::page_copy::zeroed_window(size)?);
        Ok(Some(Self {
            region: registered::RegisteredRegion::owned(Arc::clone(channel), bytes, 0..size)?,
            reservation: Some(reservation),
            bytes: size,
            slots,
        }))
    }

    #[cfg(test)]
    pub(super) fn address(&self) -> usize {
        self.region.send_buffer(0..1).unwrap().data as usize
    }

    pub(super) fn capacity(&self) -> usize {
        self.bytes / self.slots
    }

    pub(super) fn reshape(&mut self, required: usize, maximum_slots: usize) -> bool {
        if required == 0 || required > self.bytes || self.bytes > required.saturating_mul(2) {
            return false;
        }
        // No transfer is outstanding here. Repartition the same registered
        // bytes between a receive pipeline and a single source export.
        self.slots = maximum_slots.min(self.bytes / required);
        true
    }

    pub(super) fn receive(
        &mut self,
        channel: &Arc<Channel>,
        lengths: &[usize],
        timeout: Duration,
    ) -> Result<(Vec<u8>, Arc<Vec<u8>>)> {
        let (&header_size, payload) = lengths.split_first().ok_or("missing receive header")?;
        let total = payload
            .iter()
            .try_fold(0usize, |n, &size| n.checked_add(size))
            .ok_or("receive byte overflow")?;
        if payload.iter().any(|&size| size > self.capacity()) {
            return Err("receive exceeds registered window".into());
        }
        let allocation = trace::Span::new("ucx.receive_alloc_init", (total + header_size) as u64);
        let mut header = vec![0; header_size];
        let mut bytes: Vec<u8> = Vec::new();
        bytes.try_reserve_exact(total).map_err(|e| e.to_string())?;
        allocation.finish(0);
        let mut output = crate::copy_executor::page_copy::ColdOutput::new(
            &mut bytes.spare_capacity_mut()[..total],
        );
        let mut offset = 0;
        let deadline = Instant::now()
            .checked_add(timeout)
            .ok_or("receive deadline overflow")?;
        self.region.bytes_mut()?;
        let mut buffers = vec![Buffer {
            data: header.as_mut_ptr().cast(),
            length: header_size,
            region: std::ptr::null_mut(),
        }];
        for (index, &length) in payload.iter().enumerate() {
            let start = (index % self.slots) * self.capacity();
            buffers.push(self.region.send_buffer(start..start + length)?);
        }
        let post = |index: usize| -> Result<control_receive::ReceiveOperation> {
            let remaining = deadline
                .checked_duration_since(Instant::now())
                .filter(|time| !time.is_zero())
                .ok_or("UCX receive window timeout")?;
            // SAFETY: header and registered slots outlive every operation. Only
            // the next, disjoint slot is posted while copying a completed slot.
            let mut operation = unsafe {
                control_receive::ReceiveOperation::new(
                    Arc::clone(channel),
                    &buffers[index],
                    remaining,
                    index,
                )
            }?;
            operation.poll()?;
            Ok(operation)
        };
        let mut pending = Some(post(0)?);
        for (index, buffer) in buffers.iter().enumerate() {
            pending.take().unwrap().wait()?;
            let has_next = index + 1 < buffers.len();
            if has_next && (index == 0 || self.slots > 1) {
                pending = Some(post(index + 1)?);
            }
            if index > 0 {
                let length = buffer.length;
                let copying = trace::Span::new("ucx.receive_window_copy", length as u64);
                // A posted rendezvous still needs progress while cold pages are
                // copied. Bound that pause without adding workers or receive slots.
                let mut waiting = pending.is_some();
                let mut copied = 0;
                while copied < length {
                    let remaining = length - copied;
                    let amount = if waiting {
                        remaining.min(1024 * 1024)
                    } else {
                        remaining
                    };
                    // SAFETY: this slot's receive drained; the pending receive
                    // owns a different slot. The output remains private until both drain.
                    unsafe {
                        output.copy(
                            offset + copied,
                            std::slice::from_raw_parts(
                                buffer.data.cast::<u8>().add(copied),
                                amount,
                            ),
                        );
                    }
                    copied += amount;
                    if waiting {
                        let progress = trace::Span::new("ucx.receive_copy_progress", 0);
                        let result = pending.as_mut().unwrap().poll();
                        progress.finish(i32::from(result.is_err()));
                        waiting = !result?;
                    }
                }
                offset += length;
                copying.finish(0);
            }
            // Small cache budgets retain the one-slot path without borrowing
            // extra memory or reusing a slot whose bytes are still being copied.
            if has_next && pending.is_none() {
                pending = Some(post(index + 1)?);
            }
        }
        drop(output);
        // No payload bytes become readable after a short/failed receive.
        unsafe { bytes.set_len(total) };
        Ok((header, Arc::new(bytes)))
    }
}

impl Drop for CachedWindow {
    fn drop(&mut self) {
        if let Err(error) = self.region.unmap() {
            // Failed unmap retains the allocation; retain its credit as well.
            std::mem::forget(self.reservation.take());
            eprintln!("UCX receive window retained after unmap failure: {error}");
        }
    }
}

/// Receive-only ownership is deliberately separate from RegisteredRegion: an
/// uninitialized allocation must never provide a send buffer or a byte slice.
struct ReceiveSlab<'a> {
    channel: &'a Channel,
    bytes: Option<Vec<u8>>,
    size: usize,
    handle: Option<NonNull<c_void>>,
}

impl ReceiveSlab<'_> {
    fn map(&mut self) -> Result<()> {
        let mapping = trace::Span::new("ucx.region_map", self.size as u64);
        let mut handle = std::ptr::null_mut();
        // The Vec has length zero but capacity >= size. UCX maps writable host
        // storage without reading its contents; no Rust byte slice exists.
        let status = unsafe {
            tq_ucx_region_map(
                self.channel.as_ptr(),
                self.bytes.as_mut().unwrap().as_mut_ptr().cast(),
                self.size,
                &mut handle,
            )
        };
        self.handle = NonNull::new(handle);
        mapping.finish(status);
        check(status)?;
        self.handle.ok_or("UCX returned an empty registration")?;
        Ok(())
    }

    fn unmap(&mut self) -> Result<()> {
        let Some(handle) = self.handle.take() else {
            return Ok(());
        };
        let span = trace::Span::new("ucx.region_unmap", self.size as u64);
        let status = unsafe { tq_ucx_region_unmap(self.channel.as_ptr(), handle.as_ptr()) };
        if status != 0 {
            // As with RegisteredRegion, retain backing memory if UCX cannot
            // unmap it. The C channel retains its context while mappings exist.
            std::mem::forget(self.bytes.take().unwrap());
        }
        span.finish(status);
        check(status)
    }
}

impl Drop for ReceiveSlab<'_> {
    fn drop(&mut self) {
        if let Err(error) = self.unmap() {
            eprintln!("UCX receive cleanup failed; allocation retained: {error}");
        }
    }
}

pub(super) fn receive_payload(
    channel: &Channel,
    lengths: &[usize],
    timeout: Duration,
) -> Result<(Vec<u8>, Arc<Vec<u8>>)> {
    let (&header_size, payload) = lengths.split_first().ok_or("missing receive header")?;
    let total = payload
        .iter()
        .try_fold(0usize, |n, &size| n.checked_add(size))
        .ok_or("receive byte overflow")?;
    if total == 0
        || lengths.len() > protocol::MAX_FRAMES
        || header_size
            .checked_add(total)
            .is_none_or(|n| n > protocol::MAX_BYTES)
    {
        return Err("invalid receive slab size".into());
    }
    // Retain the trace name for comparison with initialized allocation. It now
    // covers allocation and the small header initialization, not payload zeroing.
    let allocation = trace::Span::new("ucx.receive_alloc_init", (total + header_size) as u64);
    let mut header = vec![0; header_size];
    let mut bytes: Vec<u8> = Vec::new();
    bytes.try_reserve_exact(total).map_err(|e| e.to_string())?;
    allocation.finish(0);
    let mut slab = ReceiveSlab {
        channel,
        bytes: Some(bytes),
        size: total,
        handle: None,
    };
    slab.map()?;
    let pointer = slab.bytes.as_mut().unwrap().as_mut_ptr();
    let mut buffers = Vec::with_capacity(lengths.len());
    buffers.push(Buffer {
        data: header.as_mut_ptr().cast(),
        length: header.len(),
        region: std::ptr::null_mut(),
    });
    let mut offset = 0;
    for &length in payload {
        buffers.push(Buffer {
            // The checked sum covers the allocation exactly, without overlap.
            // Empty frames may point one past its end and write no bytes.
            data: unsafe { pointer.add(offset).cast() },
            length,
            region: slab.handle.unwrap().as_ptr(),
        });
        offset += length;
    }
    let mut diagnostic = TransferTrace::new(buffers.len());
    // C validates actual lengths, including with tracing disabled, and drains
    // every receive on partial post, short/oversized message, error or timeout.
    // No allocation moves, resizes or becomes readable during that operation.
    let status = unsafe {
        tq_ucx_recvv(
            channel.as_ptr(),
            buffers.as_ptr(),
            buffers.len(),
            timeout.as_secs_f64(),
            diagnostic.frames_ptr(),
            diagnostic.progress_ptr(),
        )
    };
    diagnostic.emit(true, Some(1), lengths.iter().copied(), status);
    check(status)?;
    slab.unmap()?;
    let mut bytes = slab.bytes.take().unwrap();
    // SAFETY: only exact successful receives reach this point. All disjoint
    // ranges have been initialized, every request drained, and the MR unmapped.
    // On any failure Drop sees a length-zero Vec and never publishes its bytes.
    unsafe { bytes.set_len(total) };
    Ok((header, Arc::new(bytes)))
}
