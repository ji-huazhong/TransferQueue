// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

//! Row metadata stays constant-sized when every row has the same value.
//! Legacy MessagePack boundaries still encode/decode ordinary arrays.
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::ops::Index;

#[derive(Clone, Debug)]
pub enum RowValues<T> {
    Repeated { value: T, count: usize },
    PerRow(Vec<T>),
}

impl<T> Default for RowValues<T> {
    fn default() -> Self {
        Self::PerRow(vec![])
    }
}

impl<T> RowValues<T> {
    pub fn len(&self) -> usize {
        match self {
            Self::Repeated { count, .. } => *count,
            Self::PerRow(values) => values.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn repeated(&self) -> Option<&T> {
        match self {
            Self::Repeated { value, .. } => Some(value),
            Self::PerRow(_) => None,
        }
    }

    pub fn iter(&self) -> impl ExactSizeIterator<Item = &T> + DoubleEndedIterator {
        (0..self.len()).map(|row| &self[row])
    }
}

impl<T: Clone + PartialEq> RowValues<T> {
    pub fn push(&mut self, value: T) {
        match self {
            _ if self.is_empty() => {
                *self = Self::Repeated { value, count: 1 };
            }
            Self::Repeated {
                value: first,
                count,
            } if *first == value => *count += 1,
            Self::Repeated {
                value: first,
                count,
            } => {
                let mut values = vec![first.clone(); *count];
                values.push(value);
                *self = Self::PerRow(values);
            }
            Self::PerRow(values) => values.push(value),
        }
    }

    /// Avoid cloning a dense shape once per row, including in storage layout
    /// and merges of metadata from multiple endpoints.
    pub fn push_ref(&mut self, value: &T) {
        if let Self::Repeated {
            value: first,
            count,
        } = self
            && *count > 0
            && first == value
        {
            *count += 1;
        } else {
            self.push(value.clone());
        }
    }

    pub fn from_refs<'a>(values: impl IntoIterator<Item = &'a T>) -> Self
    where
        T: 'a,
    {
        let mut rows = Self::default();
        for value in values {
            rows.push_ref(value);
        }
        rows
    }

    pub fn select(&self, positions: &[usize]) -> Self {
        Self::from_refs(positions.iter().map(|&row| &self[row]))
    }

    pub fn into_vec(self) -> Vec<T> {
        match self {
            Self::Repeated { value, count } => vec![value; count],
            Self::PerRow(values) => values,
        }
    }
}

impl<T> Index<usize> for RowValues<T> {
    type Output = T;
    fn index(&self, row: usize) -> &T {
        match self {
            Self::Repeated { value, count } => {
                assert!(row < *count, "row metadata index out of bounds");
                value
            }
            Self::PerRow(values) => &values[row],
        }
    }
}

impl<T: PartialEq> PartialEq for RowValues<T> {
    fn eq(&self, other: &Self) -> bool {
        if self.len() != other.len() {
            return false;
        }
        if self.is_empty() {
            return true;
        }
        match (self.repeated(), other.repeated()) {
            (Some(a), Some(b)) => a == b,
            _ => self.iter().eq(other.iter()),
        }
    }
}
impl<T: Eq> Eq for RowValues<T> {}

impl<T: Clone + PartialEq> FromIterator<T> for RowValues<T> {
    fn from_iter<I: IntoIterator<Item = T>>(values: I) -> Self {
        let mut rows = Self::default();
        for value in values {
            rows.push(value);
        }
        rows
    }
}

impl<T: Clone + PartialEq> From<Vec<T>> for RowValues<T> {
    fn from(values: Vec<T>) -> Self {
        if let Some(first) = values.first()
            && values.iter().all(|v| v == first)
        {
            Self::Repeated {
                value: first.clone(),
                count: values.len(),
            }
        } else {
            Self::PerRow(values)
        }
    }
}

impl<T: Clone + PartialEq> From<&[T]> for RowValues<T> {
    fn from(values: &[T]) -> Self {
        Self::from_refs(values)
    }
}

impl<T: Serialize> Serialize for RowValues<T> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_seq(self.iter())
    }
}

impl<'de, T: Deserialize<'de> + Clone + PartialEq> Deserialize<'de> for RowValues<T> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Vec::<T>::deserialize(deserializer).map(Self::from)
    }
}

#[cfg(test)]
impl<T: Clone> std::ops::IndexMut<usize> for RowValues<T> {
    fn index_mut(&mut self, row: usize) -> &mut T {
        if let Self::Repeated { value, count } = self {
            *self = Self::PerRow(vec![value.clone(); *count]);
        }
        let Self::PerRow(values) = self else {
            unreachable!()
        };
        &mut values[row]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constant_shapes_stay_compact_through_selection_and_legacy_roundtrip() {
        let shape = vec![2, 4];
        let rows = RowValues::from_refs(std::iter::repeat_n(&shape, 4096));
        assert!(matches!(&rows, RowValues::Repeated { count: 4096, .. }));
        let selected = rows.select(&[4095, 1, 1, 0]);
        assert!(matches!(&selected, RowValues::Repeated { count: 4, .. }));
        let encoded = rmp_serde::to_vec(&selected).unwrap();
        assert_eq!(
            rmp_serde::from_slice::<Vec<Vec<usize>>>(&encoded).unwrap(),
            vec![shape; 4]
        );
        assert_eq!(
            rmp_serde::from_slice::<RowValues<Vec<usize>>>(&encoded).unwrap(),
            selected
        );
    }

    #[test]
    fn variable_and_empty_rows_preserve_order_and_lengths() {
        let mut values = RowValues::default();
        for value in [0, 0, 3, 1, 0] {
            values.push(value);
        }
        assert!(matches!(&values, RowValues::PerRow(_)));
        assert_eq!(values.select(&[2, 0, 3, 2]).into_vec(), vec![3, 0, 1, 3]);
        assert!(values.select(&[]).is_empty());
        let same = RowValues::Repeated { value: 2, count: 3 };
        assert_eq!(same, RowValues::PerRow(vec![2, 2, 2]));
        let mut empty = RowValues::Repeated { value: 9, count: 0 };
        assert_eq!(empty, RowValues::Repeated { value: 2, count: 0 });
        assert_eq!(empty, RowValues::default());
        empty.push_ref(&2);
        assert_eq!(empty.into_vec(), vec![2]);
    }
}
