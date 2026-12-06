// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

// Test-only candidate: bounded column groups with one complete publication.
// The wire prototype is test-only too; production clients are unchanged.
pub(crate) mod wire {
    include!("bounded_column_wire.rs");
}
use super::*;
use crate::{
    batch_budget::{Budget, Permit},
    protocol::Field,
};
use std::{collections::HashSet, ops::Range};

struct Layout {
    request: Request,
    rows: Vec<Range<usize>>,
    capacity: usize,
}

impl Layout {
    fn new(request: Request, capacity: usize, frame_limit: usize) -> Result<Self> {
        if capacity == 0
            || frame_limit == 0
            || frame_limit > protocol::MAX_BYTES / 2
            || request.version != protocol::VERSION
            || request.op != "put"
            || request.callback.is_some()
            || request.parser_args.is_some()
            || request.read_lease.is_some()
            || request.select_fields.is_some()
            || request.keys.is_empty()
            || request.keys.iter().any(String::is_empty)
            || request.partition.is_empty()
            || request.fields.is_empty()
            || request.fields.len() >= protocol::MAX_FRAMES
        {
            return Err("unsupported bounded column group".into());
        }
        StorageIndex::default().validate_put(&request)?;
        let header = rmp_serde::to_vec_named(&request).map_err(|e| e.to_string())?;
        if header.len() > protocol::MAX_BYTES / 2 {
            return Err("group metadata exceeds the control budget".into());
        }
        for field in &request.fields {
            field.validate_rows(request.keys.len())?;
        }
        let mut rows = vec![];
        let mut start = 0;
        let mut bytes = 0usize;
        let mut columns = vec![0usize; request.fields.len()];
        for row in 0..request.keys.len() {
            let sizes: Vec<_> = request.fields.iter().map(|f| f.sizes[row]).collect();
            let weight = sizes
                .iter()
                .try_fold(0usize, |sum, n| sum.checked_add(*n))
                .ok_or("row byte overflow")?;
            if weight > capacity || sizes.iter().any(|&n| n > frame_limit) {
                return Err("one row exceeds bounded column group".into());
            }
            if weight > capacity - bytes
                || columns
                    .iter()
                    .zip(&sizes)
                    .any(|(&n, &size)| size > frame_limit - n)
            {
                rows.push(start..row);
                start = row;
                bytes = 0;
                columns.fill(0);
            }
            bytes += weight;
            for (n, size) in columns.iter_mut().zip(sizes) {
                *n += size;
            }
        }
        rows.push(start..request.keys.len());
        Ok(Self {
            request,
            rows,
            capacity,
        })
    }

    fn group(&self, index: usize, budget: &Arc<Budget>) -> Result<Group> {
        let rows = self.rows.get(index).ok_or("group index out of bounds")?;
        let positions: Vec<_> = rows.clone().collect();
        let mut request = self.request.clone();
        request.keys = request.keys[rows.clone()].to_vec();
        request.tags = request
            .tags
            .as_ref()
            .map(|tags| tags[rows.clone()].to_vec());
        request.parser_args = request
            .parser_args
            .as_ref()
            .map(|args| args[rows.clone()].to_vec());
        for field in &mut request.fields {
            field.shapes = field.shapes.select(&positions);
            field.sizes = field.sizes.select(&positions);
        }
        let lengths = request
            .fields
            .iter()
            .map(|f| f.validate_rows(rows.len()))
            .collect::<Result<Vec<_>>>()?;
        let payload = (0..lengths.len()).map(|_| None).collect();
        // Charge the full permitted allocation capacity, not logical lengths.
        // A future receiver must acquire this permit before allocating or posting.
        let permit = budget
            .reserve(self.capacity, false)?
            .ok_or("group budget exhausted")?;
        Ok(Group {
            request,
            payload,
            lengths,
            retained: 0,
            owners: HashSet::new(),
            capacity: self.capacity,
            failed: false,
            _permit: permit,
        })
    }
}

struct Group {
    request: Request,
    payload: Vec<Option<Frame>>,
    lengths: Vec<usize>,
    retained: usize,
    owners: HashSet<usize>,
    capacity: usize,
    failed: bool,
    // Last: completed owned frames are released before their credit.
    _permit: Permit,
}

impl Group {
    fn accept(&mut self, field: usize, frame: Frame) -> Result<()> {
        let valid = !self.failed
            && self.lengths.get(field) == Some(&frame.len())
            && self.payload.get(field).is_some_and(Option::is_none);
        if !valid {
            self.failed = true;
            return Err("invalid or duplicate group fragment".into());
        }
        let (identity, capacity) = match &frame {
            Frame::Owned(bytes) => (None, bytes.capacity()),
            Frame::Shared { owner, .. } => (Some(Arc::as_ptr(owner) as usize), owner.capacity()),
        };
        let fresh = identity.is_none_or(|id| !self.owners.contains(&id));
        if fresh && capacity > self.capacity - self.retained {
            self.failed = true;
            return Err("group retained capacity exceeded".into());
        }
        if fresh {
            self.retained += capacity;
            if let Some(id) = identity {
                self.owners.insert(id);
            }
        }
        self.payload[field] = Some(frame);
        Ok(())
    }

    fn commit(self, service: &Service) -> Result<PreparedReply> {
        if self.failed || self.payload.iter().any(Option::is_none) {
            return Err("incomplete or rejected group".into());
        }
        // This is the existing typed installation, under its original partition
        // lock. No serialized oversized packet or partial column PUT is used.
        // Keep credit through dispatch and response construction, including errors.
        let result = service.dispatch(
            self.request,
            self.payload.into_iter().map(Option::unwrap).collect(),
        );
        drop(self._permit);
        result
    }
}

fn request(sizes: &[Vec<usize>]) -> Request {
    let rows = sizes[0].len();
    let mut request: Request = serde_json::from_value(serde_json::json!({
        "version": protocol::VERSION, "op": "put", "partition": "p",
        "keys": (0..rows).map(|i| format!("k{i}")).collect::<Vec<_>>()
    }))
    .unwrap();
    request.fields = sizes
        .iter()
        .enumerate()
        .map(|(i, sizes)| Field {
            name: format!("f{i}"),
            kind: "tensor".into(),
            dtype: "uint8".into(),
            shapes: sizes.iter().map(|&n| vec![n]).collect(),
            sizes: sizes.clone().into(),
        })
        .collect();
    request.tags = Some(
        (0..rows)
            .map(|i| protocol::map([("index".into(), i.into())]))
            .collect(),
    );
    request
}

fn read(service: &Service, request: &Request) -> PreparedReply {
    let mut read = request.clone();
    read.op = "get".into();
    read.fields.clear();
    read.tags = None;
    service.dispatch(read, vec![]).unwrap()
}

#[test]
fn ragged_groups_preserve_all_rows_tags_and_bounds_without_load_constants() {
    for capacity in [7, 11, 29] {
        for frame_limit in [4, 7, 19] {
            let original = request(&[vec![3, 0, 2, 4, 1], vec![1, 3, 0, 2, 1]]);
            let layout = Layout::new(original.clone(), capacity, frame_limit).unwrap();
            let budget = Budget::new(capacity, 1, 1.0).unwrap();
            let service = Service::default();
            assert_eq!(
                layout
                    .rows
                    .iter()
                    .flat_map(Clone::clone)
                    .collect::<Vec<_>>(),
                (0..5).collect::<Vec<_>>()
            );
            for index in 0..layout.rows.len() {
                let mut group = layout.group(index, &budget).unwrap();
                assert!(group.lengths.iter().all(|&n| n <= frame_limit));
                assert!(group.lengths.iter().sum::<usize>() <= capacity);
                assert!(layout.group(index, &budget).is_err());
                for field in (0..group.lengths.len()).rev() {
                    let mut bytes = Vec::with_capacity(group.lengths[field]);
                    for r in layout.rows[index].clone() {
                        bytes.extend(std::iter::repeat_n(
                            (field * 10 + r) as u8,
                            original.fields[field].sizes[r],
                        ));
                    }
                    group.accept(field, bytes.into()).unwrap();
                }
                group.commit(&service).unwrap();
                assert_eq!(budget.usage().unwrap(), (0, 0));
            }
            let PreparedReply::Read { columns, .. } = read(&service, &original) else {
                panic!()
            };
            for (field, column) in columns.into_iter().enumerate() {
                let (_, bytes) = column.into_frame(None);
                let expected: Vec<_> = (0..5)
                    .flat_map(|r| {
                        std::iter::repeat_n((field * 10 + r) as u8, original.fields[field].sizes[r])
                    })
                    .collect();
                assert_eq!(&*bytes, expected.as_slice());
            }
            let state = service.partitions.read().unwrap()["p"].clone();
            let state = state.read().unwrap();
            for (i, key) in original.keys.iter().enumerate() {
                assert_eq!(
                    state.storage_index.rows[key].tags,
                    original.tags.as_ref().unwrap()[i]
                );
            }
        }
    }
}

#[test]
fn partial_group_keeps_old_values_and_tags_then_publishes_without_copying() {
    let original = request(&[vec![2; 2], vec![2; 2]]);
    let service = Service::default();
    service
        .dispatch(original.clone(), vec![vec![1; 4].into(), vec![2; 4].into()])
        .unwrap();
    let old_read = read(&service, &original);
    let mut replacement = original.clone();
    replacement.tags = Some(vec![protocol::map([("new".into(), true.into())]); 2]);
    let layout = Layout::new(replacement, 8, 4).unwrap();
    let budget = Budget::new(8, 1, 1.0).unwrap();
    let mut group = layout.group(0, &budget).unwrap();
    let bytes = Arc::new(vec![3; 4]);
    let address = bytes.as_ptr();
    group
        .accept(
            0,
            Frame::Shared {
                owner: bytes,
                range: 0..4,
            },
        )
        .unwrap();
    let during = read(&service, &original).into_frames(None).unwrap();
    assert_eq!(&*during[1], &[1; 4]);
    assert_eq!(&*during[2], &[2; 4]);
    let state = service.partitions.read().unwrap()["p"].clone();
    assert_eq!(
        state.read().unwrap().storage_index.rows["k0"].tags,
        original.tags.as_ref().unwrap()[0]
    );
    group.accept(1, vec![4; 4].into()).unwrap();
    group.commit(&service).unwrap();
    let new_read = read(&service, &original).into_frames(None).unwrap();
    assert_eq!(new_read[1].as_ptr(), address);
    assert_eq!(&*new_read[2], &[4; 4]);
    let old_read = old_read.into_frames(None).unwrap();
    assert_eq!(&*old_read[1], &[1; 4]);
    assert_eq!(&*old_read[2], &[2; 4]);
    assert_eq!(budget.usage().unwrap(), (0, 0));
}

#[test]
fn malformed_missing_and_overcapacity_fragments_never_publish_or_leak_credit() {
    for case in 0..5 {
        let layout = Layout::new(request(&[vec![2; 2], vec![2; 2]]), 8, 4).unwrap();
        let budget = Budget::new(8, 1, 1.0).unwrap();
        let service = Service::default();
        let mut group = layout.group(0, &budget).unwrap();
        group.accept(0, vec![1; 4].into()).unwrap();
        match case {
            0 => (), // Missing field.
            1 => assert!(group.accept(0, vec![1; 4].into()).is_err()),
            2 => assert!(group.accept(9, vec![1; 4].into()).is_err()),
            3 => assert!(group.accept(1, vec![1; 3].into()).is_err()),
            _ => {
                let mut bytes = Vec::with_capacity(16);
                bytes.extend_from_slice(&[1; 4]);
                assert!(group.accept(1, bytes.into()).is_err());
            }
        }
        assert!(group.commit(&service).is_err());
        assert!(service.partitions.read().unwrap().is_empty());
        assert_eq!(budget.usage().unwrap(), (0, 0));
    }
}

#[test]
fn shared_capacity_is_charged_once_and_cancellation_releases_frames_before_credit() {
    let layout = Layout::new(request(&[vec![2; 2], vec![2; 2]]), 8, 4).unwrap();
    let budget = Budget::new(8, 1, 1.0).unwrap();
    let mut group = layout.group(0, &budget).unwrap();
    let owner = Arc::new(vec![1; 8]);
    let weak = Arc::downgrade(&owner);
    group
        .accept(
            0,
            Frame::Shared {
                owner: owner.clone(),
                range: 0..4,
            },
        )
        .unwrap();
    group
        .accept(1, Frame::Shared { owner, range: 4..8 })
        .unwrap();
    assert_eq!(group.retained, 8);
    drop(group);
    assert!(weak.upgrade().is_none());
    assert_eq!(budget.usage().unwrap(), (0, 0));
}

#[test]
fn schema_conflict_at_commit_is_revalidated_without_partial_publication() {
    let original = request(&[vec![2; 2], vec![2; 2]]);
    let layout = Layout::new(original.clone(), 8, 4).unwrap();
    let budget = Budget::new(8, 1, 1.0).unwrap();
    let service = Service::default();
    let mut group = layout.group(0, &budget).unwrap();
    group.accept(0, vec![7; 4].into()).unwrap();
    group.accept(1, vec![8; 4].into()).unwrap();
    let mut conflicting = original.clone();
    conflicting.fields[1].dtype = "int8".into();
    service
        .dispatch(conflicting, vec![vec![1; 4].into(), vec![2; 4].into()])
        .unwrap();
    assert!(group.commit(&service).is_err());
    let packet = read(&service, &original).into_frames(None).unwrap();
    assert_eq!(&*packet[1], &[1; 4]);
    assert_eq!(&*packet[2], &[2; 4]);
    assert_eq!(budget.usage().unwrap(), (0, 0));
}

#[test]
fn callbacks_invalid_sizes_and_duplicate_keys_fail_before_reserving() {
    let mut original = request(&[vec![2; 2], vec![2; 2]]);
    assert!(Layout::new(original.clone(), 3, 4).is_err());
    assert!(Layout::new(original.clone(), 8, 1).is_err());
    original.callback = Some(Value::Binary(vec![]));
    assert!(Layout::new(original.clone(), 8, 4).is_err());
    original.callback = None;
    original.keys[1] = original.keys[0].clone();
    assert!(Layout::new(original, 8, 4).is_err());
}

#[test]
fn concurrent_reads_observe_complete_groups_not_mixed_columns() {
    use std::sync::{
        Barrier,
        atomic::{AtomicBool, Ordering},
    };
    let original = request(&[vec![2; 2], vec![2; 2]]);
    let service = Arc::new(Service::default());
    service
        .dispatch(original.clone(), vec![vec![0; 4].into(), vec![0; 4].into()])
        .unwrap();
    let barrier = Arc::new(Barrier::new(2));
    let done = Arc::new(AtomicBool::new(false));
    let reader = {
        let service = service.clone();
        let barrier = barrier.clone();
        let original = original.clone();
        let done = done.clone();
        std::thread::spawn(move || {
            barrier.wait();
            let mut samples = 0;
            loop {
                let packet = read(&service, &original).into_frames(None).unwrap();
                assert_eq!(&*packet[1], &*packet[2]);
                samples += 1;
                if done.load(Ordering::Acquire) {
                    return samples;
                }
            }
        })
    };
    let layout = Layout::new(original, 8, 4).unwrap();
    let budget = Budget::new(8, 1, 1.0).unwrap();
    barrier.wait();
    for value in 1..=32 {
        let mut group = layout.group(0, &budget).unwrap();
        group.accept(0, vec![value; 4].into()).unwrap();
        std::thread::yield_now();
        group.accept(1, vec![value; 4].into()).unwrap();
        group.commit(&service).unwrap();
    }
    done.store(true, Ordering::Release);
    assert!(reader.join().unwrap() > 0);
    assert_eq!(budget.usage().unwrap(), (0, 0));
}

#[test]
fn empty_columns_and_tail_groups_make_progress_without_retaining_payload() {
    let original = request(&[vec![0; 7], vec![0; 7]]);
    let layout = Layout::new(original.clone(), 1, 1).unwrap();
    assert_eq!(layout.rows.len(), 1);
    assert_eq!(layout.rows[0], 0..7);
    let budget = Budget::new(1, 1, 1.0).unwrap();
    let service = Service::default();
    let mut group = layout.group(0, &budget).unwrap();
    group.accept(1, vec![].into()).unwrap();
    group.accept(0, vec![].into()).unwrap();
    assert_eq!(group.retained, 0);
    group.commit(&service).unwrap();
    let packet = read(&service, &original).into_frames(None).unwrap();
    assert_eq!(packet.len(), 3);
    assert!(packet[1].is_empty() && packet[2].is_empty());
    assert_eq!(budget.usage().unwrap(), (0, 0));
}
