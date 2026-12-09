// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

//! Packet-local contiguous messages. Logical field boundaries stay unchanged.
use crate::{Result, buffers::Frame, protocol};
use std::{
    io::{Read, Write},
    ops::Range,
    sync::Arc,
};

const MAGIC: [u8; 8] = *b"TQX00004";

pub(super) struct Hello {
    pub address: Vec<u8>,
    pub receive_target: usize,
    pub direct_rma: bool,
    pub receive_tag: u64,
}

pub(super) fn configured_target(raw: Option<&str>) -> Result<usize> {
    let target = raw
        .unwrap_or("0")
        .parse::<usize>()
        .map_err(|_| "TQ_UCX_COALESCE_BYTES must be a nonnegative byte count".to_string())?;
    if target > protocol::MAX_BYTES {
        return Err("TQ_UCX_COALESCE_BYTES exceeds the packet byte limit".into());
    }
    Ok(target)
}

pub(super) fn write_hello(
    stream: &mut impl Write,
    address: &[u8],
    receive_target: usize,
    direct_rma: bool,
    receive_tag: u64,
) -> Result<()> {
    if address.is_empty()
        || address.len() > 65536
        || receive_target > protocol::MAX_BYTES
        || receive_tag == 0
    {
        return Err("invalid UCX bootstrap capabilities".into());
    }
    let mut bytes = MAGIC.to_vec();
    bytes.extend_from_slice(&(receive_target as u64).to_le_bytes());
    bytes.extend_from_slice(&u64::from(direct_rma).to_le_bytes());
    bytes.extend_from_slice(&receive_tag.to_le_bytes());
    bytes.extend_from_slice(&(address.len() as u64).to_le_bytes());
    bytes.extend_from_slice(address);
    stream
        .write_all(&bytes)
        .map_err(|e| format!("UCX write bootstrap: {e}"))
}

pub(super) fn read_hello(stream: &mut impl Read) -> Result<Hello> {
    let mut magic = [0; 8];
    stream
        .read_exact(&mut magic)
        .map_err(|e| format!("UCX read version: {e}"))?;
    if magic != MAGIC {
        return Err("unsupported UCX bootstrap version; upgrade both peers".into());
    }
    let mut header = [0; 32];
    stream
        .read_exact(&mut header)
        .map_err(|e| format!("UCX read capabilities: {e}"))?;
    let target = u64::from_le_bytes(header[..8].try_into().unwrap());
    let flags = u64::from_le_bytes(header[8..16].try_into().unwrap());
    let receive_tag = u64::from_le_bytes(header[16..24].try_into().unwrap());
    let length = u64::from_le_bytes(header[24..].try_into().unwrap());
    if flags > 1
        || target > protocol::MAX_BYTES as u64
        || receive_tag == 0
        || !(1..=65536).contains(&length)
    {
        return Err("invalid UCX bootstrap capabilities".into());
    }
    let mut address = vec![0; length as usize];
    stream
        .read_exact(&mut address)
        .map_err(|e| format!("UCX read worker address: {e}"))?;
    Ok(Hello {
        address,
        receive_target: target as usize,
        direct_rma: flags == 1,
        receive_tag,
    })
}

#[derive(Debug, PartialEq, Eq)]
pub(super) struct Layout {
    pub logical: Vec<usize>,
    pub wire: Vec<usize>,
}

impl Layout {
    pub fn new(logical: Vec<usize>, wire: Vec<usize>) -> Result<Self> {
        protocol::validate_lengths(logical.len(), logical.iter().copied())?;
        protocol::validate_lengths(wire.len(), wire.iter().copied())?;
        if logical[0] != wire[0] || logical.iter().sum::<usize>() != wire.iter().sum::<usize>() {
            return Err("UCX wire lengths do not cover the logical packet".into());
        }
        Ok(Self { logical, wire })
    }

    pub fn counts(&self) -> [u8; 16] {
        let mut bytes = [0; 16];
        bytes[..8].copy_from_slice(&(self.logical.len() as u64).to_le_bytes());
        bytes[8..].copy_from_slice(&(self.wire.len() as u64).to_le_bytes());
        bytes
    }

    pub fn encoded_lengths(&self) -> Vec<u8> {
        self.logical
            .iter()
            .chain(&self.wire)
            .flat_map(|&length| (length as u64).to_le_bytes())
            .collect()
    }

    /// Validate the bounded descriptor size before allocating or reading it.
    pub fn descriptor_size(counts: [u8; 16]) -> Result<usize> {
        let logical = u64::from_le_bytes(counts[..8].try_into().unwrap());
        let wire = u64::from_le_bytes(counts[8..].try_into().unwrap());
        if !(1..=protocol::MAX_FRAMES as u64).contains(&logical)
            || !(1..=protocol::MAX_FRAMES as u64).contains(&wire)
        {
            return Err("invalid UCX logical or wire frame count".into());
        }
        Ok((logical + wire) as usize * 8)
    }

    pub fn decode(counts: [u8; 16], lengths: &[u8]) -> Result<Self> {
        if lengths.len() != Self::descriptor_size(counts)? {
            return Err("invalid UCX length descriptor size".into());
        }
        let logical = u64::from_le_bytes(counts[..8].try_into().unwrap()) as usize;
        let mut values = lengths
            .as_chunks::<8>()
            .0
            .iter()
            .map(|bytes| {
                usize::try_from(u64::from_le_bytes(*bytes))
                    .map_err(|_| "UCX frame length overflow".to_string())
            })
            .collect::<Result<Vec<_>>>()?;
        let wire = values.split_off(logical);
        Self::new(values, wire)
    }
}

/// `range` indexes the source allocation, not necessarily one logical frame.
/// A merged Shared run can span several views of that same allocation.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct Run {
    pub source: usize,
    pub range: Range<usize>,
}

impl Run {
    pub fn bytes<'a>(&self, packet: &'a [Frame]) -> &'a [u8] {
        match &packet[self.source] {
            Frame::Owned(bytes) => &bytes[self.range.clone()],
            Frame::Shared { owner, .. } => &owner[self.range.clone()],
        }
    }
}

/// Zero disables coalescing, retaining every original message (including empty
/// frames). A positive limit splits maximal adjacent runs, without packing,
/// reordering, crossing a packet, or retaining unrelated allocation gaps.
pub(super) fn plan(packet: &[Frame], limit: usize) -> Result<(Layout, Vec<Run>)> {
    if limit > protocol::MAX_BYTES {
        return Err("UCX message target exceeds packet limit".into());
    }
    for frame in packet {
        if let Frame::Shared {
            owner,
            range,
            registration_end,
        } = frame
            && (range.start > range.end
                || range.end > owner.len()
                || registration_end.is_some_and(|end| {
                    range.is_empty()
                        || range.end != owner.len()
                        || end < range.end
                        || end > owner.capacity()
                }))
        {
            return Err("invalid shared frame range".into());
        }
    }
    protocol::validate_packet(packet)?;
    let mut runs: Vec<Run> = vec![];
    for (source, frame) in packet.iter().enumerate() {
        let range = match frame {
            Frame::Owned(bytes) => 0..bytes.len(),
            Frame::Shared { range, .. } => range.clone(),
        };
        // Metadata stays a separate message; zero-length payload fields stay
        // in logical metadata but need no wire message in coalesced mode.
        if limit > 0 && source > 0 {
            if range.is_empty() {
                continue;
            }
            if let Some(previous) = runs.last_mut()
                && previous.source > 0
                && previous.range.end == range.start
                && let (Frame::Shared { owner: a, .. }, Frame::Shared { owner: b, .. }) =
                    (&packet[previous.source], frame)
                && Arc::ptr_eq(a, b)
            {
                previous.range.end = range.end;
                continue;
            }
        }
        runs.push(Run { source, range });
    }
    let mut messages = vec![];
    for run in runs {
        let step = if limit == 0 || run.source == 0 || run.range.is_empty() {
            run.range.len().max(1)
        } else {
            limit
        };
        let count = run.range.len().div_ceil(step).max(1);
        if count > protocol::MAX_FRAMES - messages.len() {
            // A tuning target must not invalidate an otherwise legal packet.
            // Fall back before any I/O rather than allocating unbounded metadata.
            return plan(packet, 0);
        }
        let mut start = run.range.start;
        for _ in 0..count {
            let end = start + step.min(run.range.end - start);
            messages.push(Run {
                source: run.source,
                range: start..end,
            });
            start = end;
        }
    }
    let layout = Layout::new(
        packet.iter().map(|frame| frame.len()).collect(),
        messages.iter().map(|run| run.range.len()).collect(),
    )?;
    Ok((layout, messages))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bootstrap_validates_versions_capabilities_and_truncation() {
        let mut bytes = vec![];
        write_hello(&mut bytes, b"worker", 8192, true, 0x5452).unwrap();
        let hello = read_hello(&mut bytes.as_slice()).unwrap();
        assert_eq!(hello.address, b"worker");
        assert_eq!(hello.receive_target, 8192);
        assert!(hello.direct_rma);
        assert_eq!(hello.receive_tag, 0x5452);
        for end in 0..bytes.len() {
            assert!(read_hello(&mut &bytes[..end]).is_err());
        }
        assert!(
            read_hello(&mut 4096u64.to_le_bytes().as_slice())
                .err()
                .unwrap()
                .contains("version")
        );
        for (range, value) in [(8..16, u64::MAX), (16..24, 2), (24..32, 0), (32..40, 65537)] {
            let mut invalid = bytes.clone();
            invalid[range].copy_from_slice(&value.to_le_bytes());
            assert!(read_hello(&mut invalid.as_slice()).is_err());
        }
        let mut legacy = bytes.clone();
        legacy[..8].copy_from_slice(b"TQX00003");
        assert!(read_hello(&mut legacy.as_slice()).is_err());
        assert!(write_hello(&mut vec![], b"", 0, false, 1).is_err());
        assert!(write_hello(&mut vec![], b"worker", 0, false, 0).is_err());
        assert_eq!(configured_target(None).unwrap(), 0);
        assert_eq!(configured_target(Some("8388608")).unwrap(), 8388608);
        for bad in ["", "-1", "8MiB", "268435457"] {
            assert!(configured_target(Some(bad)).is_err());
        }
    }

    fn packet() -> Vec<Frame> {
        let mut packet = vec![Frame::Owned(vec![42])];
        packet.extend(Frame::split_payload((0..35).collect(), &[9, 0, 12, 14]).unwrap());
        packet
    }

    #[test]
    fn coalesces_across_fields_without_copying_or_losing_empty_fields() {
        let packet = packet();
        let source = packet[1].as_ptr();
        let (layout, runs) = plan(&packet, 8).unwrap();
        assert_eq!(layout.logical, [1, 9, 0, 12, 14]);
        assert_eq!(layout.wire, [1, 8, 8, 8, 8, 3]);
        let received: Vec<_> = runs
            .iter()
            .skip(1)
            .flat_map(|r| r.bytes(&packet))
            .copied()
            .collect();
        assert_eq!(received, (0..35).collect::<Vec<_>>());
        for run in &runs[1..] {
            assert_eq!(
                run.bytes(&packet).as_ptr(),
                source.wrapping_add(run.range.start)
            );
        }
        assert_eq!(
            Layout::decode(layout.counts(), &layout.encoded_lengths()).unwrap(),
            layout
        );
    }

    #[test]
    fn registration_padding_never_changes_wire_lengths_or_exposes_spare_bytes() {
        let mut bytes = Vec::with_capacity(64);
        bytes.extend(0..24);
        let mut packet = vec![Frame::Owned(vec![42])];
        packet.extend(Frame::split_payload(bytes, &[8, 0, 16, 0]).unwrap());
        let (original, _) = plan(&packet, 7).unwrap();
        packet[3].register_spare(64).unwrap();
        let (padded, runs) = plan(&packet, 7).unwrap();
        assert_eq!(padded, original);
        let received: Vec<_> = runs
            .iter()
            .skip(1)
            .flat_map(|run| run.bytes(&packet))
            .copied()
            .collect();
        assert_eq!(received, (0..24).collect::<Vec<_>>());
        let Frame::Shared {
            registration_end, ..
        } = &mut packet[3]
        else {
            unreachable!();
        };
        *registration_end = Some(65);
        assert!(plan(&packet, 7).is_err());
    }

    #[test]
    fn does_not_merge_gaps_overlaps_reordering_or_distinct_allocations() {
        let a = Arc::new((0..32).collect::<Vec<_>>());
        let b = Arc::new((0..32).collect::<Vec<_>>());
        let mut packet = vec![Frame::Owned(vec![42])];
        for (owner, range) in [
            (&a, 0..4),
            (&a, 6..10),
            (&a, 8..12),
            (&a, 2..6),
            (&b, 6..10),
        ] {
            packet.push(Frame::shared(Arc::clone(owner), range));
        }
        let (layout, runs) = plan(&packet, 16).unwrap();
        assert_eq!(layout.logical, layout.wire);
        assert_eq!(
            runs.iter().map(|r| r.source).collect::<Vec<_>>(),
            [0, 1, 2, 3, 4, 5]
        );
    }

    #[test]
    fn disabled_mode_keeps_messages_and_owned_frames_only_split() {
        let packet = packet();
        let (layout, _) = plan(&packet, 0).unwrap();
        assert_eq!(layout.logical, layout.wire);
        let packet = vec![
            Frame::Owned(vec![42]),
            Frame::Owned(vec![1; 17]),
            Frame::Owned(vec![2; 3]),
        ];
        let (layout, _) = plan(&packet, 8).unwrap();
        assert_eq!(layout.wire, [1, 8, 8, 1, 3]);
        let (empty, _) = plan(&[Frame::Owned(vec![42]), Frame::Owned(vec![])], 8).unwrap();
        assert_eq!(empty.logical, [1, 0]);
        assert_eq!(empty.wire, [1]);
    }

    #[test]
    fn rejects_invalid_lengths_bounds_and_excessive_descriptors_before_allocation() {
        assert!(Layout::new(vec![], vec![]).is_err());
        assert!(Layout::new(vec![1, 4], vec![2, 3]).is_err());
        assert!(Layout::new(vec![1, 4], vec![1, 3]).is_err());
        assert!(Layout::new(vec![1, usize::MAX], vec![1]).is_err());
        assert!(Layout::descriptor_size([0; 16]).is_err());
        assert!(Layout::descriptor_size([255; 16]).is_err());
        let good = Layout::new(vec![1, 4], vec![1, 2, 2]).unwrap();
        assert!(Layout::decode(good.counts(), &[0; 8]).is_err());
        let mut bytes = good.encoded_lengths();
        bytes[8..16].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(Layout::decode(good.counts(), &bytes).is_err());
        assert!(plan(&[Frame::shared(Arc::new(vec![1]), 0..2)], 8).is_err());
        assert!(plan(&packet(), protocol::MAX_BYTES + 1).is_err());
        let (fallback, _) = plan(
            &[
                Frame::Owned(vec![1]),
                Frame::Owned(vec![0; protocol::MAX_FRAMES]),
            ],
            1,
        )
        .unwrap();
        assert_eq!(fallback.logical, fallback.wire);
    }

    #[test]
    fn original_dense_shard_can_merge_without_changing_logical_data() {
        let column = 17 * 128 * 1024;
        let mut packet = vec![Frame::Owned(vec![42])];
        packet.extend(Frame::split_payload(vec![3; column * 15], &[column; 15]).unwrap());
        let (layout, _) = plan(&packet, 8 * 1024 * 1024).unwrap();
        assert_eq!(layout.logical.len(), 16);
        assert_eq!(
            layout.wire,
            [
                1,
                8 * 1024 * 1024,
                8 * 1024 * 1024,
                8 * 1024 * 1024,
                8257536
            ]
        );
    }
}
