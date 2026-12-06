// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

//! Layout hints change transfer order, never the caller's result order.
use crate::{Result, protocol::Field};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ReadGroup {
    pub source: usize,
    pub rows: Vec<usize>,
}

pub struct ReadPlan {
    pub order: Vec<usize>,
    pub ranges: Vec<(usize, usize)>,
}

pub fn validate_order(order: &[usize], count: usize) -> Result<()> {
    let mut seen = vec![false; count];
    if order.len() != count {
        return Err("read order must cover every output row".into());
    }
    for &row in order {
        if row >= count || std::mem::replace(&mut seen[row], true) {
            return Err("read order must be a permutation of output rows".into());
        }
    }
    Ok(())
}

fn byte_ranges(order: &[usize], sizes: &[usize], limit: usize) -> Vec<(usize, usize)> {
    let (mut start, mut bytes) = (0, 0);
    let mut ranges = vec![];
    for (index, &row) in order.iter().enumerate() {
        if sizes[row] > limit - bytes {
            ranges.push((start, index));
            start = index;
            bytes = 0;
        }
        bytes += sizes[row];
    }
    ranges.push((start, order.len()));
    ranges
}

fn rpc_count(plan: &ReadPlan, sources: &[usize]) -> usize {
    plan.ranges
        .iter()
        .map(|&(a, b)| {
            plan.order[a..b]
                .iter()
                .map(|&row| sources[row])
                .collect::<BTreeSet<_>>()
                .len()
        })
        .sum()
}

/// Pack at most one contiguous storage group per source into each chunk.
/// Large groups split by bytes; different sources share remaining capacity.
/// Hints are optional and never authorize bypassing response validation.
pub fn plan(
    fields: &[Field],
    count: usize,
    groups: Vec<ReadGroup>,
    limit: usize,
) -> Result<ReadPlan> {
    let _planning = crate::trace::Span::new("read_plan.build", 0);
    if count == 0 || limit == 0 {
        return Err("read plan requires rows and a positive byte limit".into());
    }
    let mut sizes = vec![0usize; count];
    for field in fields {
        field.validate_rows(count)?;
        for (total, size) in sizes.iter_mut().zip(field.sizes.iter()) {
            *total = total.checked_add(*size).ok_or("read row size overflow")?;
        }
    }
    if sizes.iter().any(|&size| size > limit) {
        return Err("one row exceeds chunk_bytes; increase the configured chunk size".into());
    }
    let groups = if groups.is_empty() {
        vec![ReadGroup {
            source: 0,
            rows: (0..count).collect(),
        }]
    } else {
        groups
    };
    validate_order(
        &groups
            .iter()
            .flat_map(|g| g.rows.iter().copied())
            .collect::<Vec<_>>(),
        count,
    )?;
    let mut row_sources = vec![0; count];
    for group in &groups {
        for &row in &group.rows {
            row_sources[row] = group.source;
        }
    }
    let mut sources: BTreeMap<usize, VecDeque<VecDeque<usize>>> = BTreeMap::new();
    for group in groups {
        if group.rows.is_empty() {
            return Err("empty read group".into());
        }
        sources
            .entry(group.source)
            .or_default()
            .push_back(group.rows.into());
    }
    let mut sources: VecDeque<_> = sources.into_values().collect();
    let mut plan = ReadPlan {
        order: Vec::with_capacity(count),
        ranges: vec![],
    };
    while !sources.is_empty() {
        let start = plan.order.len();
        let mut remaining = limit;
        let active = sources.len();
        for _ in 0..active {
            let mut source = sources.pop_front().unwrap();
            let group = source.front_mut().unwrap();
            while group.front().is_some_and(|&row| sizes[row] <= remaining) {
                let row = group.pop_front().unwrap();
                remaining -= sizes[row];
                plan.order.push(row);
            }
            if group.is_empty() {
                source.pop_front();
            }
            if !source.is_empty() {
                sources.push_back(source);
            }
        }
        // Every source's first row fits an empty chunk. Byte accounting and
        // the positive row count therefore guarantee progress, even for zeros.
        if plan.order.len() == start {
            return Err("read planner made no progress".into());
        }
        plan.ranges.push((start, plan.order.len()));
        sources.rotate_left(usize::from(sources.len() > 1));
    }
    // Fragmented storage must not turn a bounded batch into one RPC per row.
    // Compare with the original logical-order plan, using actual source/byte
    // metadata. Prefer packing over increasing RPC count; retain physical order
    // when it fits that budget. This is not a hardware or workload threshold.
    let original_order: Vec<_> = (0..count).collect();
    let original = ReadPlan {
        ranges: byte_ranges(&original_order, &sizes, limit),
        order: original_order,
    };
    let budget = rpc_count(&original, &row_sources);
    if rpc_count(&plan, &row_sources) > budget {
        plan.ranges = byte_ranges(&plan.order, &sizes, limit);
        if rpc_count(&plan, &row_sources) > budget {
            return Ok(original);
        }
    }
    Ok(plan)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn field(sizes: &[usize]) -> Field {
        Field {
            name: "x".into(),
            kind: "tensor".into(),
            dtype: "uint8".into(),
            shapes: sizes.iter().map(|&s| vec![s]).collect(),
            sizes: sizes.into(),
        }
    }
    #[test]
    fn preserves_groups_budgets_and_every_logical_position() {
        let sizes = [3, 0, 7, 2, 5, 4, 1];
        let groups = vec![
            ReadGroup {
                source: 3,
                rows: vec![6, 2, 1],
            },
            ReadGroup {
                source: 3,
                rows: vec![4],
            },
            ReadGroup {
                source: 8,
                rows: vec![5, 0, 3],
            },
        ];
        let p = plan(&[field(&sizes)], sizes.len(), groups, 8).unwrap();
        validate_order(&p.order, sizes.len()).unwrap();
        for &(a, b) in &p.ranges {
            assert!(p.order[a..b].iter().map(|&i| sizes[i]).sum::<usize>() <= 8);
        }
        let primary: Vec<_> = p
            .order
            .iter()
            .copied()
            .filter(|r| [6, 2, 1, 4].contains(r))
            .collect();
        assert_eq!(primary, [6, 2, 1, 4]);
        for &(a, b) in &p.ranges {
            let rows = &p.order[a..b];
            assert!(!rows.contains(&4) || !rows.iter().any(|r| [6, 2, 1].contains(r)));
        }
    }
    #[test]
    fn rejects_bad_hints_and_handles_empty_payload_rows() {
        for order in [vec![0, 0], vec![0], vec![0, 2]] {
            assert!(
                plan(
                    &[field(&[1, 1])],
                    2,
                    vec![ReadGroup {
                        source: 0,
                        rows: order
                    }],
                    2
                )
                .is_err()
            );
        }
        assert!(plan(&[field(&[3])], 1, vec![], 2).is_err());
        assert_eq!(
            plan(&[field(&[0, 0])], 2, vec![], 1).unwrap().ranges,
            [(0, 2)]
        );
        assert_eq!(
            plan(&[field(&[2, 2, 2])], 3, vec![], 4).unwrap().ranges,
            [(0, 2), (2, 3)]
        );
    }

    #[test]
    fn fragmented_storage_does_not_amplify_rpc_count() {
        let groups = (0..100)
            .map(|row| ReadGroup {
                source: row % 2,
                rows: vec![row],
            })
            .collect();
        let p = plan(&[field(&[1; 100])], 100, groups, 20).unwrap();
        assert_eq!(p.ranges.len(), 5);
        assert!(rpc_count(&p, &(0..100).map(|row| row % 2).collect::<Vec<_>>()) <= 10);
    }
}
