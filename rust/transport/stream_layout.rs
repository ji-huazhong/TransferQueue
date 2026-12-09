// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

//! Checked diagnostic layout. No transport handles and no unsafe memory access.
use crate::Result;
use serde::{Deserialize, Serialize};
use std::ops::Range;

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Config {
    pub rows: usize,
    pub columns: usize,
    pub row_bytes: usize,
    pub message_bytes: usize,
    pub owners: usize,
    pub slots: usize,
    pub rounds: usize,
    pub copy_output: bool,
    /// Diagnostic-only shared product executor; None keeps one copier per owner.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub copy_workers: Option<usize>,
    /// Output row -> source row, supplied by the workload, not guessed here.
    pub order: Vec<usize>,
    /// Optional transport-only replay: owner -> packet -> header/payload sizes.
    /// Dimensions still describe the total payload; no dense scatter is used.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub packets: Option<Vec<Vec<Vec<usize>>>>,
    /// Isolate request-wait backoff only in the packet replay diagnostic.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_poll: Option<bool>,
}

impl Config {
    pub fn validate(&self) -> Result<()> {
        if self.copy_workers.is_some_and(|n| !(1..=64).contains(&n))
            || (self.copy_workers.is_some() && (!self.copy_output || self.packets.is_some()))
        {
            return Err("shared copy workers require output copy and a limit in 1..64".into());
        }
        if self.active_poll.is_some() && self.packets.is_none() {
            return Err("active polling override requires packet replay".into());
        }
        if self.rows == 0
            || self.columns == 0
            || self.row_bytes == 0
            || !(1..=64).contains(&self.owners)
            || self.owners > self.columns
            || !(1..=8).contains(&self.slots)
            || !(1..=8).contains(&self.rounds)
            || self.message_bytes < self.row_bytes
            || self.message_bytes > crate::protocol::MAX_BYTES
            || self.order.len() != self.rows
        {
            return Err("invalid stream probe dimensions or resources".into());
        }
        self.rows
            .checked_mul(self.columns)
            .and_then(|n| n.checked_mul(self.row_bytes))
            .filter(|&n| n <= isize::MAX as usize)
            .ok_or("stream payload overflow")?;
        self.window_bytes()
            .checked_mul(self.owners)
            .and_then(|n| n.checked_mul(self.slots))
            .filter(|&n| n <= crate::protocol::MAX_BYTES)
            .ok_or("stream receive windows exceed total diagnostic budget")?;
        if let Some(owners) = &self.packets {
            if self.copy_output || owners.len() != self.owners {
                return Err(
                    "packet replay requires one plan per owner and no output scatter".into(),
                );
            }
            let mut total = 0usize;
            for packets in owners {
                if packets.is_empty() || packets.len() > 65536 {
                    return Err("invalid replay packet count".into());
                }
                for packet in packets {
                    if !(2..=crate::protocol::MAX_FRAMES).contains(&packet.len())
                        || packet[0] == 0
                        || packet
                            .iter()
                            .skip(1)
                            .any(|&n| n == 0 || n > self.window_bytes())
                    {
                        return Err("invalid replay message lengths".into());
                    }
                    let bytes = packet
                        .iter()
                        .try_fold(0usize, |s, n| s.checked_add(*n))
                        .filter(|&n| n <= crate::protocol::MAX_BYTES)
                        .ok_or("replay packet exceeds byte budget")?;
                    total = total
                        .checked_add(bytes - packet[0])
                        .ok_or("replay size overflow")?;
                }
            }
            if total != self.rows * self.columns * self.row_bytes {
                return Err("replay payload differs from workload dimensions".into());
            }
        }
        let mut seen = vec![false; self.rows];
        for &row in &self.order {
            if row >= self.rows || std::mem::replace(&mut seen[row], true) {
                return Err("stream row order must be a complete permutation".into());
            }
        }
        Ok(())
    }
    pub fn window_bytes(&self) -> usize {
        self.message_bytes / self.row_bytes * self.row_bytes
    }
    pub fn columns_for(&self, owner: usize) -> Range<usize> {
        self.columns * owner / self.owners..self.columns * (owner + 1) / self.owners
    }
    pub fn owner_bytes(&self, owner: usize) -> usize {
        if let Some(owners) = &self.packets {
            return owners[owner].iter().flat_map(|p| p.iter().skip(1)).sum();
        }
        self.columns_for(owner).len() * self.rows * self.row_bytes
    }
    pub fn source_registration_budget(&self) -> usize {
        if let Some(owners) = &self.packets {
            return owners
                .iter()
                .map(|packets| {
                    packets
                        .iter()
                        .map(|p| p.iter().skip(1).sum::<usize>())
                        .max()
                        .unwrap()
                })
                .sum();
        }
        self.rows * self.columns * self.row_bytes
    }
    pub fn inverse(&self) -> Vec<usize> {
        let mut result = vec![0; self.rows];
        for (output, &source) in self.order.iter().enumerate() {
            result[source] = output;
        }
        result
    }
    pub fn ranges(&self, owner: usize) -> Vec<Range<usize>> {
        let column_bytes = self.rows * self.row_bytes;
        let mut ranges = Vec::new();
        for column in 0..self.columns_for(owner).len() {
            let base = column * column_bytes;
            for start in (0..column_bytes).step_by(self.window_bytes()) {
                ranges.push(base + start..base + (start + self.window_bytes()).min(column_bytes));
            }
        }
        ranges
    }
    pub fn scatter(
        &self,
        source: &[u8],
        offset: usize,
        output: &mut [u8],
        inverse: &[usize],
    ) -> Result<()> {
        if !offset.is_multiple_of(self.row_bytes)
            || !source.len().is_multiple_of(self.row_bytes)
            || offset
                .checked_add(source.len())
                .is_none_or(|end| end > output.len())
        {
            return Err("invalid stream copy range".into());
        }
        let column_bytes = self.rows * self.row_bytes;
        for (index, bytes) in source.chunks_exact(self.row_bytes).enumerate() {
            let position = offset + index * self.row_bytes;
            let column = position / column_bytes;
            let row = (position % column_bytes) / self.row_bytes;
            let destination = column * column_bytes + inverse[row] * self.row_bytes;
            output[destination..destination + self.row_bytes].copy_from_slice(bytes);
        }
        Ok(())
    }

    /// Use the actual product pool, with disjoint destinations borrowed only
    /// until the scoped call completes. No extra payload allocation or lease.
    pub fn scatter_with_executor(
        &self,
        source: &[u8],
        offset: usize,
        output: &mut [u8],
        inverse: &[usize],
        executor: &crate::copy_executor::CopyExecutor,
    ) -> Result<()> {
        if self.row_bytes == 0
            || !offset.is_multiple_of(self.row_bytes)
            || !source.len().is_multiple_of(self.row_bytes)
            || offset
                .checked_add(source.len())
                .is_none_or(|end| end > output.len())
            || inverse.len() != self.rows
        {
            return Err("invalid shared stream copy range".into());
        }
        let column_bytes = self
            .rows
            .checked_mul(self.row_bytes)
            .filter(|&n| n > 0)
            .ok_or("invalid stream column size")?;
        let mut ranges = Vec::with_capacity(source.len() / self.row_bytes);
        for start in (0..source.len()).step_by(self.row_bytes) {
            let position = offset + start;
            let column = position / column_bytes;
            let row = position % column_bytes / self.row_bytes;
            if inverse[row] >= self.rows {
                return Err("invalid stream inverse row".into());
            }
            let destination = column
                .checked_mul(column_bytes)
                .and_then(|base| base.checked_add(inverse[row] * self.row_bytes))
                .ok_or("stream destination overflow")?;
            if destination
                .checked_add(self.row_bytes)
                .is_none_or(|end| end > output.len())
            {
                return Err("stream destination exceeds output".into());
            }
            ranges.push((destination, start));
        }
        ranges.sort_unstable();
        let mut targets = Vec::with_capacity(ranges.len());
        let mut plans = Vec::with_capacity(ranges.len());
        let mut remaining = output;
        let mut cursor = 0;
        for (destination, start) in ranges {
            if destination < cursor {
                return Err("overlapping stream destinations".into());
            }
            let (_, tail) = remaining.split_at_mut(destination - cursor);
            let (target, tail) = tail.split_at_mut(self.row_bytes);
            remaining = tail;
            cursor = destination + self.row_bytes;
            // SAFETY: MaybeUninit<u8> has identical layout. These exclusively
            // borrowed, initialized slices come from non-overlapping splits.
            // CopyExecutor only writes and drains all work before returning;
            // failure never introduces uninitialized bytes into the output.
            let target =
                unsafe { std::slice::from_raw_parts_mut(target.as_mut_ptr().cast(), target.len()) };
            targets.push(target);
            plans.push(crate::copy_executor::CopyPlan::new(vec![
                &source[start..start + self.row_bytes],
            ])?);
        }
        executor.copy(targets, &plans, false, "stream.output_copy_worker")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_executor_preserves_permuted_tail_windows_under_concurrent_producers() {
        let config = Config {
            rows: 7,
            columns: 3,
            row_bytes: 5,
            message_bytes: 16,
            owners: 2,
            slots: 2,
            rounds: 2,
            copy_output: true,
            copy_workers: Some(4),
            order: vec![6, 0, 2, 5, 1, 4, 3],
            packets: None,
            active_poll: None,
        };
        config.validate().unwrap();
        let executor = crate::copy_executor::CopyExecutor::new(4).unwrap();
        std::thread::scope(|scope| {
            for producer in 0..8 {
                let (config, executor) = (&config, &executor);
                scope.spawn(move || {
                    let owner = producer % config.owners;
                    let inverse = config.inverse();
                    let mut actual = vec![253; config.owner_bytes(owner)];
                    let mut expected = actual.clone();
                    for round in 0..2 {
                        let source: Vec<_> = (0..actual.len())
                            .map(|i| (i + round + producer) as u8)
                            .collect();
                        for range in config.ranges(owner) {
                            config
                                .scatter(
                                    &source[range.clone()],
                                    range.start,
                                    &mut expected,
                                    &inverse,
                                )
                                .unwrap();
                            config
                                .scatter_with_executor(
                                    &source[range.clone()],
                                    range.start,
                                    &mut actual,
                                    &inverse,
                                    executor,
                                )
                                .unwrap();
                            assert_eq!(actual, expected);
                        }
                    }
                });
            }
        });
        let mut output = vec![253; config.owner_bytes(0)];
        let before = output.clone();
        assert!(
            config
                .scatter_with_executor(&[0; 15], 0, &mut output, &[0; 7], &executor)
                .is_err()
        );
        assert_eq!(output, before);
        assert!(
            config
                .scatter_with_executor(
                    &[0; 15],
                    output.len(),
                    &mut output,
                    &config.inverse(),
                    &executor
                )
                .is_err()
        );
        assert_eq!(output, before);
        for workers in [Some(0), Some(65)] {
            let mut bad = config.clone();
            bad.copy_workers = workers;
            assert!(bad.validate().is_err());
        }
        let mut bad = config.clone();
        bad.copy_output = false;
        assert!(bad.validate().is_err());
    }
    #[test]
    fn replay_checks_packet_budgets_and_uneven_owner_coverage() {
        let mut config = Config {
            rows: 2,
            columns: 3,
            row_bytes: 4,
            message_bytes: 12,
            owners: 2,
            slots: 2,
            rounds: 2,
            copy_output: false,
            copy_workers: None,
            order: vec![0, 1],
            packets: Some(vec![vec![vec![2, 3, 5]], vec![vec![4, 7], vec![1, 9]]]),
            active_poll: None,
        };
        config.validate().unwrap();
        assert_eq!(config.owner_bytes(0), 8);
        assert_eq!(config.owner_bytes(1), 16);
        assert_eq!(config.source_registration_budget(), 17);
        config.copy_output = true;
        assert!(config.validate().is_err());
        config.copy_output = false;
        config.packets.as_mut().unwrap()[1][1][1] = 8;
        assert!(config.validate().is_err());
        config.packets.as_mut().unwrap()[1][1][1] = 13;
        assert!(config.validate().is_err());
        config.packets.as_mut().unwrap()[1][1][1] = 9;
        config.packets.as_mut().unwrap()[0][0][0] = usize::MAX;
        assert!(config.validate().is_err());
    }

    #[test]
    fn uneven_owners_and_tail_messages_preserve_complete_permuted_values() {
        let config = Config {
            rows: 7,
            columns: 3,
            row_bytes: 5,
            message_bytes: 16,
            owners: 2,
            slots: 2,
            rounds: 2,
            copy_output: true,
            copy_workers: None,
            order: vec![6, 0, 2, 5, 1, 4, 3],
            packets: None,
            active_poll: None,
        };
        config.validate().unwrap();
        assert_eq!(config.columns_for(0), 0..1);
        assert_eq!(config.columns_for(1), 1..3);
        let inverse = config.inverse();
        for owner in 0..config.owners {
            let source: Vec<_> = (0..config.owner_bytes(owner)).map(|i| i as u8).collect();
            let mut output = vec![255; source.len()];
            let ranges = config.ranges(owner);
            assert_eq!(ranges.iter().map(Range::len).sum::<usize>(), source.len());
            for range in ranges {
                config
                    .scatter(&source[range.clone()], range.start, &mut output, &inverse)
                    .unwrap();
            }
            for column in 0..config.columns_for(owner).len() {
                for (row, &input) in config.order.iter().enumerate() {
                    let dest = (column * config.rows + row) * config.row_bytes;
                    let src = (column * config.rows + input) * config.row_bytes;
                    assert_eq!(
                        &output[dest..dest + config.row_bytes],
                        &source[src..src + config.row_bytes]
                    );
                }
            }
        }
    }
    #[test]
    fn rejects_duplicate_rows_and_total_window_budget_overflow() {
        let mut c = Config {
            rows: 2,
            columns: 2,
            row_bytes: 1,
            message_bytes: 1,
            owners: 2,
            slots: 2,
            rounds: 2,
            copy_output: true,
            copy_workers: None,
            order: vec![0, 0],
            packets: None,
            active_poll: None,
        };
        assert!(c.validate().is_err());
        c.order = vec![1, 0];
        c.message_bytes = crate::protocol::MAX_BYTES;
        assert!(c.validate().is_err());
        c.message_bytes = 2;
        c.validate().unwrap();
        c.active_poll = Some(true);
        assert!(c.validate().is_err());
        c.active_poll = None;
        assert!(c.scatter(&[1, 2, 3], 0, &mut [0, 0], &c.inverse()).is_err());
    }
}
