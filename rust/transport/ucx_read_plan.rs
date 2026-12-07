// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

//! Validated range cursor: bounded Read windows without a payload-sized plan.
use super::*;

pub(super) struct ReadPlan {
    payload: Vec<Vec<SourceSpan>>,
    lease: std::rc::Rc<ReadLease>,
    limit: usize,
    column: usize,
    source: usize,
    source_used: usize,
    destination: usize,
    destination_used: usize,
    pending: VecDeque<(Read, usize)>,
}

impl ReadPlan {
    pub fn new(
        descriptor: Descriptor,
        lease: std::rc::Rc<ReadLease>,
        limit: usize,
    ) -> Result<Self> {
        let outputs = lease.write.outputs();
        let keys = &lease.keys;
        if limit == 0
            || outputs.len() != descriptor.payload.len()
            || keys.len() != descriptor.regions.len()
        {
            return Err("invalid Read plan limits or field/region count".into());
        }
        // Validate the complete peer, including its last span, before exposing
        // even the first window. Incremental execution must not weaken checks.
        let sizes = lengths(&descriptor)?;
        for (output, size) in outputs.iter().zip(sizes) {
            let capacity = output.allocation_len();
            let mut total = 0usize;
            for range in &output.ranges {
                if range.start > range.end || range.end > capacity {
                    return Err("invalid granted output range".into());
                }
                total = total
                    .checked_add(range.len())
                    .ok_or("Read destination byte overflow")?;
            }
            if total != size {
                return Err("source does not cover output grant".into());
            }
        }
        Ok(Self {
            payload: descriptor.payload,
            lease,
            limit,
            column: 0,
            source: 0,
            source_used: 0,
            destination: 0,
            destination_used: 0,
            pending: VecDeque::new(),
        })
    }

    // Returns a bounded number of Read descriptors. Coalescing is independent
    // of window boundaries; only simultaneously contiguous source/destination
    // ranges with the same registrations can merge.
    pub fn window(&mut self, operations: usize, bytes: usize) -> Result<Vec<Read>> {
        if operations == 0 || bytes == 0 {
            return Err("Read window needs positive capacity".into());
        }
        let mut window = Vec::with_capacity(operations);
        let mut remaining = bytes;
        for _ in 0..operations {
            if remaining == 0 {
                break;
            }
            let Some((mut read, column)) = self.next_fragment() else {
                break;
            };
            if read.length > remaining {
                // At most a split tail plus the look-ahead fragment.
                self.pending.push_front((
                    Read {
                        target: unsafe { read.target.cast::<u8>().add(remaining) }.cast(),
                        source_offset: read.source_offset + remaining,
                        length: read.length - remaining,
                        ..read
                    },
                    column,
                ));
                read.length = remaining;
            }
            remaining -= read.length;
            window.push(read);
        }
        Ok(window)
    }

    pub fn exhausted(&self) -> bool {
        self.pending.is_empty() && self.payload[self.column..].iter().all(Vec::is_empty)
    }

    fn fragment(&mut self) -> Option<(Read, usize)> {
        while let Some(output) = self.lease.write.outputs().get(self.column) {
            let parts = &self.payload[self.column];
            if self.source == parts.len() {
                self.column += 1;
                self.source = 0;
                self.source_used = 0;
                self.destination = 0;
                self.destination_used = 0;
                continue;
            }
            let range = &output.ranges[self.destination];
            if self.destination_used == range.len() {
                self.destination += 1;
                self.destination_used = 0;
                continue;
            }
            let source = &parts[self.source];
            let length = (source.length - self.source_used)
                .min(range.len() - self.destination_used)
                .min(self.limit);
            let offset = range.start + self.destination_used;
            let read = Read {
                // SAFETY: full-plan validation checked each granted range, and
                // this fragment is inside it. The cursor retains all owners.
                target: unsafe { output.address().cast::<u8>().add(offset) }.cast(),
                length,
                // Final destinations are CPU copy targets. Admission replaces
                // them with registered receive slots before submitting Reads.
                local: std::ptr::null_mut(),
                remote: self.lease.keys[source.region].handle.as_ptr(),
                source_offset: source.offset + self.source_used,
            };
            self.source_used += length;
            if self.source_used == source.length {
                self.source += 1;
                self.source_used = 0;
            }
            self.destination_used += length;
            return Some((read, self.column));
        }
        None
    }

    fn next_fragment(&mut self) -> Option<(Read, usize)> {
        let (mut current, column) = self.pending.pop_front().or_else(|| self.fragment())?;
        while let Some((next, next_column)) = self.pending.pop_front().or_else(|| self.fragment()) {
            // Adjacent addresses in separate allocations must remain separate
            // CPU copy destinations, even when their source spans are contiguous.
            if column == next_column
                && current.remote == next.remote
                && current.source_offset + current.length == next.source_offset
                && (current.target as usize).checked_add(current.length)
                    == Some(next.target as usize)
                && next.length <= self.limit - current.length
            {
                current.length += next.length;
            } else {
                self.pending.push_front((next, next_column));
                break;
            }
        }
        Some((current, column))
    }
}

#[cfg(test)]
impl Iterator for ReadPlan {
    type Item = Read;

    fn next(&mut self) -> Option<Read> {
        self.next_fragment().map(|(read, _)| read)
    }
}
