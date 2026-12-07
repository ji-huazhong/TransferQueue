// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

use crate::{
    Result,
    buffers::{BufferPool, Frame},
    protocol::{Field, Request},
};
use std::{
    collections::{HashMap, HashSet},
    ops::Range,
    sync::Arc,
};

#[derive(Default)]
pub struct StorageUsage {
    pub fields: usize,
    pub logical_payload_bytes: usize,
    pub retained_payload_bytes: usize,
    pub slabs: usize,
}

struct Cell {
    slab: Arc<Vec<u8>>,
    range: Range<usize>,
    shape: Arc<Vec<usize>>,
}

/// An immutable, ordered view of a column, independent of its storage index.
/// Ranges retain the original allocations through overwrite/clear. Adjacent
/// ranges coalesce only within the same allocation; repeated rows stay distinct.
pub struct ColumnReadLease {
    pub field: Field,
    pub ranges: Vec<Frame>,
    pub payload_bytes: usize,
}

/// Validated row and frame offsets belong to the immutable snapshot. Building
/// them once avoids scanning entire source columns for every bounded transfer.
pub(crate) struct IndexedColumn {
    pub(crate) lease: ColumnReadLease,
    row_offsets: Vec<usize>,
    frame_ends: Vec<usize>,
}

impl IndexedColumn {
    #[cfg(any(feature = "ucx", test))]
    pub(crate) fn new(lease: ColumnReadLease) -> Result<Self> {
        let total = lease.field.validate_rows(lease.field.sizes.len())?;
        let mut row_offsets = Vec::with_capacity(lease.field.sizes.len() + 1);
        row_offsets.push(0usize);
        for &size in lease.field.sizes.iter() {
            row_offsets.push(row_offsets.last().unwrap() + size);
        }
        let mut end = 0usize;
        let mut frame_ends = Vec::with_capacity(lease.ranges.len());
        for frame in &lease.ranges {
            if !matches!(frame, Frame::Shared { .. }) {
                return Err("snapshot must retain its original slab".into());
            }
            end = end.checked_add(frame.len()).ok_or("source size overflow")?;
            frame_ends.push(end);
        }
        if end != total || total != lease.payload_bytes {
            return Err("source column byte length mismatch".into());
        }
        Ok(Self {
            lease,
            row_offsets,
            frame_ends,
        })
    }

    /// Reorder immutable source views without packing payload. Row boundaries
    /// may cross frames; adjacent pieces merge only within the same allocation.
    pub(crate) fn compose(columns: &[&Self], rows: &[(usize, usize)]) -> Result<ColumnReadLease> {
        let first = &columns.first().ok_or("missing source columns")?.lease;
        if rows.is_empty()
            || columns.iter().any(|column| {
                column.lease.field.name != first.field.name
                    || column.lease.field.kind != first.field.kind
                    || column.lease.field.dtype != first.field.dtype
            })
        {
            return Err("incompatible source columns".into());
        }
        if rows.iter().any(|&(source, row)| {
            columns
                .get(source)
                .is_none_or(|c| row >= c.lease.field.sizes.len())
        }) {
            return Err("source row outside snapshot".into());
        }
        let mut field = first.field.clone();
        field.sizes = crate::row_values::RowValues::from_refs(
            rows.iter()
                .map(|&(source, row)| &columns[source].lease.field.sizes[row]),
        );
        field.shapes = crate::row_values::RowValues::from_refs(
            rows.iter()
                .map(|&(source, row)| &columns[source].lease.field.shapes[row]),
        );
        let payload_bytes = field.validate_rows(rows.len())?;
        let mut ranges = vec![];
        for &(source, row) in rows {
            let column = columns[source];
            let (mut start, stop) = (column.row_offsets[row], column.row_offsets[row + 1]);
            let mut index = column.frame_ends.partition_point(|&end| end <= start);
            while start < stop {
                if column.frame_ends[index] == start {
                    index += 1;
                    continue;
                }
                let Frame::Shared { owner, range } = &column.lease.ranges[index] else {
                    unreachable!("source frames were validated");
                };
                let base = if index == 0 {
                    0
                } else {
                    column.frame_ends[index - 1]
                };
                let end = stop.min(column.frame_ends[index]);
                let piece = range.start + start - base..range.start + end - base;
                if let Some(Frame::Shared {
                    owner: previous,
                    range,
                }) = ranges.last_mut()
                    && Arc::ptr_eq(previous, owner)
                    && range.end == piece.start
                {
                    range.end = piece.end;
                } else {
                    ranges.push(Frame::Shared {
                        owner: Arc::clone(owner),
                        range: piece,
                    });
                }
                start = end;
                index += 1;
            }
        }
        Ok(ColumnReadLease {
            field,
            ranges,
            payload_bytes,
        })
    }
}

impl ColumnReadLease {
    /// Slice positions within an immutable snapshot, including duplicate keys
    /// and empty rows. Only metadata is copied; the original slabs stay alive.
    #[cfg(any(feature = "ucx", test))]
    pub(crate) fn slice(&self, rows: Range<usize>) -> Result<Self> {
        if rows.is_empty() || rows.end > self.field.sizes.len() {
            return Err("invalid snapshot row range".into());
        }
        let field = Field {
            name: self.field.name.clone(),
            kind: self.field.kind.clone(),
            dtype: self.field.dtype.clone(),
            sizes: crate::row_values::RowValues::from_refs(
                rows.clone().map(|row| &self.field.sizes[row]),
            ),
            shapes: crate::row_values::RowValues::from_refs(
                rows.clone().map(|row| &self.field.shapes[row]),
            ),
        };
        let start = self.field.sizes.iter().take(rows.start).sum::<usize>();
        let payload_bytes = field.sizes.iter().sum::<usize>();
        let end = start + payload_bytes;
        let mut cursor = 0;
        let mut ranges = vec![];
        for frame in &self.ranges {
            let Frame::Shared { owner, range } = frame else {
                return Err("snapshot must retain its original slab".into());
            };
            let next = cursor + range.len();
            let from = start.max(cursor);
            let to = end.min(next);
            if from < to {
                ranges.push(Frame::Shared {
                    owner: Arc::clone(owner),
                    range: range.start + from - cursor..range.start + to - cursor,
                });
            }
            cursor = next;
            if cursor >= end {
                break;
            }
        }
        Ok(Self {
            field,
            ranges,
            payload_bytes,
        })
    }

    /// Legacy packets require one contiguous frame per column. Keep a shared
    /// range when possible, and materialize exactly once only when necessary.
    pub(crate) fn into_frame(self, buffers: Option<&BufferPool>) -> (Field, Frame) {
        let Self {
            field,
            mut ranges,
            payload_bytes,
        } = self;
        if ranges.len() == 1 {
            let _borrow = crate::trace::Span::new("storage.borrow", payload_bytes as u64);
            return (field, ranges.pop().unwrap());
        }
        let pack = crate::trace::Span::new("storage.pack", payload_bytes as u64);
        let mut data = buffers.map_or_else(
            || Vec::with_capacity(payload_bytes),
            |pool| pool.take(payload_bytes),
        );
        for range in ranges {
            data.extend_from_slice(&range);
        }
        pack.finish(0);
        (field, data.into())
    }
}

/// Column-first metadata follows the batch projection access pattern. Payload
/// slabs and row identities keep their original ownership and ordering.
#[derive(Default)]
pub struct SimpleStorage {
    columns: HashMap<String, HashMap<u64, Cell>>,
}

impl SimpleStorage {
    pub fn usage(&self) -> StorageUsage {
        let mut usage = StorageUsage::default();
        let mut slabs = HashSet::new();
        for cell in self.columns.values().flat_map(|column| column.values()) {
            usage.fields += 1;
            usage.logical_payload_bytes += cell.range.len();
            if slabs.insert(Arc::as_ptr(&cell.slab)) {
                usage.retained_payload_bytes += cell.slab.len();
            }
        }
        usage.slabs = slabs.len();
        usage
    }

    pub fn validate<T: AsRef<[u8]>>(request: &Request, payload: &[T]) -> Result<()> {
        Self::validate_lengths(request, payload.iter().map(|data| data.as_ref().len()))
    }

    /// Schema validation depends on logical lengths, not contiguous storage.
    /// Encoded pieces and received frames must share exactly these checks.
    pub(crate) fn validate_lengths(
        request: &Request,
        lengths: impl ExactSizeIterator<Item = usize>,
    ) -> Result<()> {
        if request.fields.len() != lengths.len() {
            return Err("field/frame count mismatch".into());
        }
        for (field, length) in request.fields.iter().zip(lengths) {
            if field.validate_rows(request.keys.len())? != length {
                return Err("field byte length mismatch".into());
            }
        }
        Ok(())
    }

    pub fn put<T: Into<Frame> + AsRef<[u8]>>(
        &mut self,
        ids: &[u64],
        fields: &[Field],
        payload: Vec<T>,
    ) {
        let install = crate::trace::Span::new(
            "storage.install",
            payload.iter().map(|b| b.as_ref().len() as u64).sum(),
        );
        for (field, data) in fields.iter().zip(payload) {
            let (slab, range) = data.into().into_shared();
            let mut start = range.start;
            let column = self.columns.entry(field.name.clone()).or_default();
            column.reserve(ids.iter().filter(|id| !column.contains_key(id)).count());
            let mut stored_shape = Arc::new(vec![]);
            for ((id, size), shape) in ids.iter().zip(field.sizes.iter()).zip(field.shapes.iter()) {
                if stored_shape.as_ref() != shape {
                    stored_shape = Arc::new(shape.clone());
                }
                let end = start + size;
                column.insert(
                    *id,
                    Cell {
                        slab: slab.clone(),
                        range: start..end,
                        shape: Arc::clone(&stored_shape),
                    },
                );
                start = end;
            }
        }
        install.finish(0);
    }

    pub fn get(
        &self,
        ids: &[u64],
        name: &str,
        kind: &str,
        dtype: &str,
        byte_limit: usize,
        buffers: Option<&BufferPool>,
    ) -> Result<(Field, Frame)> {
        Ok(self
            .read_lease(ids, name, kind, dtype, byte_limit)?
            .into_frame(buffers))
    }

    /// Capture source ownership before releasing the caller's partition lock.
    /// No payload is copied or registered here, and no transport address is
    /// exported. The byte limit belongs to the caller, not the packet format.
    pub fn read_lease(
        &self,
        ids: &[u64],
        name: &str,
        kind: &str,
        dtype: &str,
        byte_limit: usize,
    ) -> Result<ColumnReadLease> {
        let mut field = Field {
            name: name.into(),
            kind: kind.into(),
            dtype: dtype.into(),
            shapes: Default::default(),
            sizes: Default::default(),
        };
        let mut total = 0usize;
        let mut ranges = vec![];
        for cell in self.cells(ids, name)? {
            // Capture layout and payload ownership from the same lookup while
            // the caller holds the partition read lock. A late failure drops
            // all partial references before returning; nothing is published.
            total = total
                .checked_add(cell.range.len())
                .filter(|size| *size <= byte_limit)
                .ok_or("get exceeds response byte limit")?;
            field.shapes.push_ref(&cell.shape);
            field.sizes.push(cell.range.len());
            if cell.range.is_empty() {
                continue;
            }
            if let Some(Frame::Shared { owner, range }) = ranges.last_mut()
                && Arc::ptr_eq(owner, &cell.slab)
                && range.end == cell.range.start
            {
                range.end = cell.range.end;
            } else {
                ranges.push(Frame::Shared {
                    owner: Arc::clone(&cell.slab),
                    range: cell.range.clone(),
                });
            }
        }
        Ok(ColumnReadLease {
            field,
            ranges,
            payload_bytes: total,
        })
    }

    pub fn layout(&self, ids: &[u64], name: &str, kind: &str, dtype: &str) -> Result<Field> {
        let mut field = Field {
            name: name.into(),
            kind: kind.into(),
            dtype: dtype.into(),
            shapes: Default::default(),
            sizes: Default::default(),
        };
        for cell in self.cells(ids, name)? {
            field.shapes.push_ref(&cell.shape);
            field.sizes.push(cell.range.len());
        }
        Ok(field)
    }

    // Resolve all missing values before budget checking, preserving error
    // precedence. These borrowed cells never escape the partition read lock.
    fn cells<'a>(&'a self, ids: &[u64], name: &str) -> Result<Vec<&'a Cell>> {
        if ids.is_empty() {
            return Ok(vec![]);
        }
        let column = self
            .columns
            .get(name)
            .ok_or_else(|| "payload missing for published field".to_string())?;
        ids.iter()
            .map(|id| {
                column
                    .get(id)
                    .ok_or_else(|| "payload missing for published field".to_string())
            })
            .collect()
    }

    /// Ephemeral row-order hints only: no address or storage ownership crosses
    /// the wire. GET rechecks the actual ranges under its own partition lock.
    pub fn read_groups(
        &self,
        ids: &[u64],
        fields: &[Field],
    ) -> Result<Vec<crate::read_plan::ReadGroup>> {
        let _plan = crate::trace::Span::new("storage.read_plan", 0);
        let primary = fields
            .iter()
            .map(|f| f.validate_rows(ids.len()).map(|n| (n, f)))
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .max_by_key(|(bytes, _)| *bytes)
            .ok_or("read plan requires fields")?
            .1;
        let cell = |row: usize, field: &str| {
            self.columns
                .get(field)
                .and_then(|column| column.get(&ids[row]))
                .ok_or_else(|| "read plan payload missing".to_string())
        };
        let mut slabs = HashMap::new();
        let mut order = vec![];
        for row in 0..ids.len() {
            let value = cell(row, &primary.name)?;
            let next = slabs.len();
            let slab = *slabs.entry(Arc::as_ptr(&value.slab)).or_insert(next);
            order.push((slab, value.range.start, row));
        }
        order.sort_unstable();
        let mut groups: Vec<crate::read_plan::ReadGroup> = vec![];
        let mut previous = None;
        for (_, _, row) in order {
            let adjacent = if let Some(previous) = previous {
                let mut adjacent = true;
                for field in fields {
                    let a = cell(previous, &field.name)?;
                    let b = cell(row, &field.name)?;
                    adjacent &= Arc::ptr_eq(&a.slab, &b.slab) && a.range.end == b.range.start;
                }
                adjacent
            } else {
                false
            };
            if !adjacent {
                groups.push(crate::read_plan::ReadGroup {
                    source: 0,
                    rows: vec![],
                });
            }
            groups.last_mut().unwrap().rows.push(row);
            previous = Some(row);
        }
        Ok(groups)
    }

    pub fn clear(&mut self, id: u64, fields: &Option<Vec<String>>) {
        if let Some(fields) = fields {
            for field in fields {
                let empty = self.columns.get_mut(field).is_some_and(|column| {
                    column.remove(&id);
                    column.is_empty()
                });
                if empty {
                    self.columns.remove(field);
                }
            }
        } else {
            self.columns.retain(|_, column| {
                column.remove(&id);
                !column.is_empty()
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn indexed_columns_reuse_ragged_rows_across_frame_boundaries() {
        let source = |sizes: &[usize], parts: &[&[u8]]| {
            IndexedColumn::new(ColumnReadLease {
                field: field(sizes),
                ranges: parts
                    .iter()
                    .map(|part| Frame::Shared {
                        owner: Arc::new(part.to_vec()),
                        range: 0..part.len(),
                    })
                    .collect(),
                payload_bytes: sizes.iter().sum(),
            })
            .unwrap()
        };
        let a = source(&[0, 3, 2, 0], &[&[], &[1, 2], &[], &[3, 4, 5]]);
        let b = source(&[1, 0, 2], &[&[6, 7], &[8]]);
        for (rows, expected) in [
            (vec![(0, 1), (1, 2), (0, 1)], vec![1, 2, 3, 7, 8, 1, 2, 3]),
            (vec![(0, 0), (0, 3), (1, 1)], vec![]),
            (vec![(1, 0), (0, 2)], vec![6, 4, 5]),
        ] {
            let result = IndexedColumn::compose(&[&a, &b], &rows).unwrap();
            assert_eq!(result.field.sizes.len(), rows.len());
            assert_eq!(result.payload_bytes, expected.len());
            assert_eq!(result.into_frame(None).1.as_ref(), expected);
        }
        assert!(IndexedColumn::compose(&[&a, &b], &[(0, 4)]).is_err());
        assert!(IndexedColumn::compose(&[&a, &b], &[(2, 0)]).is_err());
        let mut invalid = b.lease;
        invalid.payload_bytes += 1;
        assert!(IndexedColumn::new(invalid).is_err());
    }

    #[test]
    fn repeated_shapes_are_shared_without_coupling_row_updates() {
        let mut storage = SimpleStorage::default();
        storage.put(&[1, 2, 3], &[field(&[2, 2, 1])], vec![vec![1, 2, 3, 4, 5]]);
        assert!(Arc::ptr_eq(
            &storage.columns["x"][&1].shape,
            &storage.columns["x"][&2].shape
        ));
        let before = storage
            .read_lease(&[1, 2, 3], "x", "tensor", "uint8", 5)
            .unwrap();
        storage.put(&[2, 2], &[field(&[1, 3])], vec![vec![6, 7, 8, 9]]);
        let after = storage
            .read_lease(&[2, 1, 3], "x", "tensor", "uint8", 6)
            .unwrap();
        assert_eq!(before.field.shapes.into_vec(), [vec![2], vec![2], vec![1]]);
        assert_eq!(after.field.shapes.into_vec(), [vec![3], vec![2], vec![1]]);
        assert_eq!(
            after
                .ranges
                .iter()
                .flat_map(|r| r.iter().copied())
                .collect::<Vec<_>>(),
            [7, 8, 9, 1, 2, 5]
        );
    }

    fn field(sizes: &[usize]) -> Field {
        Field {
            name: "x".into(),
            kind: "tensor".into(),
            dtype: "uint8".into(),
            shapes: sizes.iter().map(|&n| vec![n]).collect(),
            sizes: sizes.into(),
        }
    }

    #[test]
    fn sparse_column_clear_keeps_other_rows_and_releases_empty_indexes() {
        let mut storage = SimpleStorage::default();
        let mut y = field(&[2]);
        y.name = "y".into();
        storage.put(&[1, 2], &[field(&[2, 2])], vec![vec![1, 2, 3, 4]]);
        storage.put(&[2], &[y], vec![vec![5, 6]]);
        let lease = storage.read_lease(&[2], "y", "tensor", "uint8", 2).unwrap();
        storage.clear(2, &Some(vec!["y".into(), "missing".into(), "y".into()]));
        assert!(!storage.columns.contains_key("y"));
        assert_eq!(storage.usage().fields, 2);
        assert_eq!(lease.ranges[0].as_ref(), [5, 6]);
        storage.clear(1, &None);
        assert_eq!(
            storage
                .get(&[2], "x", "tensor", "uint8", 2, None)
                .unwrap()
                .1
                .as_ref(),
            [3, 4]
        );
        storage.clear(2, &None);
        assert!(storage.columns.is_empty());
        assert!(
            storage
                .read_lease(&[], "missing", "tensor", "uint8", 0)
                .unwrap()
                .ranges
                .is_empty()
        );
    }

    #[test]
    fn fragmented_read_lease_keeps_original_ranges_after_storage_changes() {
        let mut storage = SimpleStorage::default();
        let slab = Arc::new(vec![200, 201, 1, 2, 3, 4, 5, 6, 202]);
        let weak = Arc::downgrade(&slab);
        storage.put(
            &[1, 2, 3],
            &[field(&[2, 2, 2])],
            vec![Frame::Shared {
                owner: Arc::clone(&slab),
                range: 2..8,
            }],
        );
        storage.put(&[4, 5], &[field(&[1, 0])], vec![vec![7]]);
        let lease = storage
            .read_lease(&[3, 1, 2, 2, 5, 4], "x", "tensor", "uint8", 9)
            .unwrap();
        assert_eq!(lease.payload_bytes, 9);
        assert_eq!(lease.ranges.len(), 4);
        assert_eq!(
            lease.field.sizes.iter().copied().collect::<Vec<_>>(),
            [2, 2, 2, 2, 0, 1]
        );
        for (view, expected) in lease.ranges.iter().zip([6..8, 2..6, 4..6]) {
            let Frame::Shared { owner, range } = view else {
                panic!("read lease copied source bytes");
            };
            assert!(Arc::ptr_eq(owner, &slab));
            assert_eq!(*range, expected);
        }
        storage.put(&[2], &[field(&[2])], vec![vec![99, 98]]);
        for id in 1..=5 {
            storage.clear(id, &None);
        }
        drop(storage);
        drop(slab);
        assert!(weak.upgrade().is_some());
        let expected = [5, 6, 1, 2, 3, 4, 3, 4, 7];
        assert_eq!(
            lease
                .ranges
                .iter()
                .flat_map(|r| r.iter().copied())
                .collect::<Vec<_>>(),
            expected
        );
        // Compatibility materialization owns its bytes; source leases can end.
        let (_, frame) = lease.into_frame(None);
        assert_eq!(frame.as_ref(), expected);
        assert!(weak.upgrade().is_none());
    }

    #[test]
    fn read_leases_preserve_variable_empty_repeated_and_projected_rows() {
        let values = [vec![1, 2], vec![], vec![3], vec![4, 5, 6], vec![]];
        let mut storage = SimpleStorage::default();
        for (id, bytes) in values.iter().enumerate() {
            storage.put(&[id as u64], &[field(&[bytes.len()])], vec![bytes.clone()]);
        }
        for a in 0..5 {
            for b in 0..5 {
                for c in 0..5 {
                    let ids = [a, b, c];
                    let expected: Vec<_> = ids.iter().flat_map(|&i| values[i].clone()).collect();
                    let ids: Vec<_> = ids.iter().map(|&i| i as u64).collect();
                    let lease = storage.read_lease(&ids, "x", "tensor", "uint8", 9).unwrap();
                    assert!(lease.ranges.iter().all(|r| !r.is_empty()));
                    assert_eq!(lease.payload_bytes, expected.len());
                    for start in 0..ids.len() {
                        for end in start + 1..=ids.len() {
                            let sliced = lease.slice(start..end).unwrap();
                            let expected: Vec<_> = ids[start..end]
                                .iter()
                                .flat_map(|&i| values[i as usize].clone())
                                .collect();
                            assert_eq!(sliced.field.sizes.len(), end - start);
                            assert_eq!(sliced.payload_bytes, expected.len());
                            assert_eq!(
                                sliced
                                    .ranges
                                    .iter()
                                    .flat_map(|frame| frame.iter().copied())
                                    .collect::<Vec<_>>(),
                                expected
                            );
                        }
                    }
                    assert!(lease.slice(0..0).is_err());
                    assert!(lease.slice(0..ids.len() + 1).is_err());
                    let (_, bytes) = lease.into_frame(None);
                    assert_eq!(bytes.as_ref(), expected);
                }
            }
        }
        let empty = storage
            .read_lease(&[1, 4], "x", "tensor", "uint8", 0)
            .unwrap();
        assert_eq!(empty.field.sizes.len(), 2);
        assert!(empty.ranges.is_empty());
        assert_eq!(empty.payload_bytes, 0);
        assert!(empty.slice(1..2).unwrap().ranges.is_empty());
    }

    #[test]
    fn read_lease_rejects_budget_and_missing_values_without_retaining_sources() {
        let mut storage = SimpleStorage::default();
        let slab = Arc::new(vec![1, 2, 3, 4]);
        storage.put(
            &[1, 2],
            &[field(&[2, 2])],
            vec![Frame::Shared {
                owner: Arc::clone(&slab),
                range: 0..4,
            }],
        );
        let owners = Arc::strong_count(&slab);
        assert!(
            storage
                .read_lease(&[1, 2], "x", "tensor", "uint8", 3)
                .is_err()
        );
        assert!(
            storage
                .read_lease(&[1, 9], "x", "tensor", "uint8", 9)
                .is_err()
        );
        assert_eq!(
            storage
                .read_lease(&[1, 9], "x", "tensor", "uint8", 1)
                .err()
                .unwrap(),
            "payload missing for published field"
        );
        assert!(
            storage
                .read_lease(&[1], "missing", "tensor", "uint8", 9)
                .is_err()
        );
        assert_eq!(Arc::strong_count(&slab), owners);
    }

    #[test]
    fn received_column_ranges_keep_offsets_and_survive_clear_without_copying() {
        let mut storage = SimpleStorage::default();
        let slab = Arc::new(vec![200, 201, 1, 2, 3, 4, 11, 12, 13, 14, 202]);
        let weak = Arc::downgrade(&slab);
        let mut second = field(&[2, 2]);
        second.name = "y".into();
        storage.put(
            &[0, 1],
            &[field(&[2, 2]), second],
            vec![
                Frame::Shared {
                    owner: Arc::clone(&slab),
                    range: 2..6,
                },
                Frame::Shared {
                    owner: Arc::clone(&slab),
                    range: 6..10,
                },
            ],
        );
        assert_eq!(storage.usage().slabs, 1);
        assert_eq!(storage.usage().logical_payload_bytes, 8);
        assert_eq!(storage.usage().retained_payload_bytes, 11);
        let (_, x) = storage
            .get(&[0, 1], "x", "tensor", "uint8", 4, None)
            .unwrap();
        let (_, y) = storage
            .get(&[0, 1], "y", "tensor", "uint8", 4, None)
            .unwrap();
        assert_eq!(x.as_ptr(), unsafe { slab.as_ptr().add(2) });
        assert_eq!(y.as_ptr(), unsafe { slab.as_ptr().add(6) });
        storage.clear(0, &None);
        storage.put(&[1], &[field(&[2])], vec![vec![91, 92]]);
        storage.clear(1, &None);
        drop(slab);
        assert_eq!(x.as_ref(), &[1, 2, 3, 4]);
        assert_eq!(y.as_ref(), &[11, 12, 13, 14]);
        assert_eq!(storage.usage().retained_payload_bytes, 0);
        drop(x);
        assert!(weak.upgrade().is_some());
        drop(y);
        assert!(weak.upgrade().is_none());
    }

    #[test]
    fn whole_read_plan_covers_reordered_blocks_and_stale_hints_are_safe() {
        let mut storage = SimpleStorage::default();
        for base in [0, 4, 8] {
            storage.put(
                &(base..base + 4).collect::<Vec<_>>(),
                &[field(&[2; 4])],
                vec![
                    (base * 2..base * 2 + 8)
                        .map(|n| n as u8)
                        .collect::<Vec<_>>(),
                ],
            );
        }
        let ids = vec![1, 10, 11, 2, 3, 4, 5, 6, 7, 8, 9, 0];
        let fields = vec![storage.layout(&ids, "x", "tensor", "uint8").unwrap()];
        let groups = storage.read_groups(&ids, &fields).unwrap();
        assert_eq!(groups.len(), 3);
        let plan = crate::read_plan::plan(&fields, ids.len(), groups, 8).unwrap();
        assert_eq!(plan.ranges.len(), 3);
        for &(a, b) in &plan.ranges {
            let keys: Vec<_> = plan.order[a..b].iter().map(|&i| ids[i]).collect();
            let (_, frame) = storage.get(&keys, "x", "tensor", "uint8", 8, None).unwrap();
            assert!(matches!(frame, Frame::Shared { .. }));
            let expected: Vec<_> = keys
                .iter()
                .flat_map(|&n| [n as u8 * 2, n as u8 * 2 + 1])
                .collect();
            assert_eq!(frame.as_ref(), expected);
        }
        // A later overwrite may invalidate contiguity, but never the requested
        // values or ownership rules. No stale pointer came from the hint.
        let first: Vec<_> = plan.order[..4].iter().map(|&i| ids[i]).collect();
        storage.put(&[first[1]], &[field(&[2])], vec![vec![99, 98]]);
        let (_, frame) = storage
            .get(&first, "x", "tensor", "uint8", 8, None)
            .unwrap();
        assert!(matches!(frame, Frame::Owned(_)));
        assert_eq!(&frame[2..4], &[99, 98]);
    }

    #[test]
    fn contiguous_view_survives_overwrite_clear_and_storage_drop() {
        let mut storage = SimpleStorage::default();
        storage.put(
            &[1, 2, 3],
            &[field(&[2, 2, 2])],
            vec![vec![1, 2, 3, 4, 5, 6]],
        );
        let slab = &storage.columns["x"][&1].slab;
        let address = slab[2..].as_ptr();
        let weak = Arc::downgrade(slab);
        let (_, view) = storage
            .get(&[2, 3], "x", "tensor", "uint8", 4, None)
            .unwrap();
        assert_eq!(view.as_ptr(), address);
        storage.put(&[2], &[field(&[2])], vec![vec![9, 9]]);
        for id in [1, 2, 3] {
            storage.clear(id, &None);
        }
        assert_eq!(storage.usage().retained_payload_bytes, 0);
        drop(storage);
        assert!(weak.upgrade().is_some());
        assert_eq!(view.as_ref(), [3, 4, 5, 6]);
        drop(view);
        assert!(weak.upgrade().is_none());
    }

    #[test]
    fn reordered_repeated_and_cross_slab_rows_materialize_in_request_order() {
        let mut storage = SimpleStorage::default();
        storage.put(
            &[1, 2, 3],
            &[field(&[2, 2, 2])],
            vec![vec![1, 2, 3, 4, 5, 6]],
        );
        storage.put(&[4], &[field(&[2])], vec![vec![7, 8]]);
        for (ids, expected) in [
            (vec![3, 1], vec![5, 6, 1, 2]),
            (vec![2, 2], vec![3, 4, 3, 4]),
            (vec![3, 4], vec![5, 6, 7, 8]),
        ] {
            let (_, bytes) = storage.get(&ids, "x", "tensor", "uint8", 4, None).unwrap();
            assert!(matches!(bytes, Frame::Owned(_)));
            assert_eq!(bytes.as_ref(), expected);
        }
        let (_, view) = storage
            .get(&[1, 2], "x", "tensor", "uint8", 4, None)
            .unwrap();
        let mut writable = view.into_owned();
        writable.fill(99);
        assert_eq!(
            storage
                .get(&[1, 2], "x", "tensor", "uint8", 4, None)
                .unwrap()
                .1
                .as_ref(),
            [1, 2, 3, 4]
        );
    }

    #[test]
    fn variable_and_empty_rows_preserve_layout_and_enforce_budget() {
        let mut storage = SimpleStorage::default();
        storage.put(&[1, 2, 3], &[field(&[2, 0, 3])], vec![vec![1, 2, 3, 4, 5]]);
        let (layout, view) = storage
            .get(&[1, 2, 3], "x", "tensor", "uint8", 5, None)
            .unwrap();
        assert_eq!(layout.sizes.into_vec(), [2, 0, 3]);
        assert!(matches!(view, Frame::Shared { .. }));
        assert_eq!(view.as_ref(), [1, 2, 3, 4, 5]);
        assert!(
            storage
                .get(&[1, 2, 3], "x", "tensor", "uint8", 4, None)
                .is_err()
        );
        assert!(
            storage
                .get(&[2], "x", "tensor", "uint8", 0, None)
                .unwrap()
                .1
                .is_empty()
        );
        assert!(
            storage
                .get(&[], "x", "tensor", "uint8", 0, None)
                .unwrap()
                .1
                .is_empty()
        );
    }
}

#[cfg(test)]
mod storage_metadata_probe {
    include!("../scripts/diagnostics/storage_probe.rs");
}
