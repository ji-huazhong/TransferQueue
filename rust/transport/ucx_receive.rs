// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

//! Receive into spare capacity; publish bytes only after exact-length completion.
use super::*;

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
    let mut bytes = Vec::new();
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
