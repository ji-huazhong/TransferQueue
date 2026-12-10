// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

use crate::row_values::RowValues;
use rmpv::Value;
use serde::{Deserialize, Serialize};

pub const VERSION: u32 = 1;
pub const MAX_BYTES: usize = 256 * 1024 * 1024;
pub const MAX_FRAMES: usize = 1025;
pub type Packet = Vec<Vec<u8>>;
pub type ResponsePacket = Vec<crate::buffers::Frame>;

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct Field {
    pub name: String,
    pub kind: String,
    pub dtype: String,
    pub shapes: RowValues<Vec<usize>>,
    pub sizes: RowValues<usize>,
}

/// Compact transport/Python-boundary metadata. Dense row descriptions remain
/// compact in Field throughout native planning, validation and output.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ColumnLayout {
    pub name: String,
    pub kind: String,
    pub dtype: String,
    pub layout: RowLayout,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(tag = "format", rename_all = "snake_case")]
pub enum RowLayout {
    Dense {
        shape: Vec<usize>,
        size: usize,
    },
    Variable {
        shapes: Vec<Vec<usize>>,
        sizes: Vec<usize>,
    },
    // A first-dimension ragged column has one common tail shape. Preserve the
    // lengths even for zero-width tails; byte sizes alone cannot recover them.
    Jagged {
        tail: Vec<usize>,
        lengths: Vec<usize>,
        sizes: Vec<usize>,
    },
    // Objects have no tensor shape. Keep that invariant once per column;
    // exporting one empty Python list per row creates needless GC pressure.
    Object {
        sizes: Vec<usize>,
    },
}

impl ColumnLayout {
    pub fn from_field(field: Field) -> Self {
        let layout = if field.kind == "tensor"
            && !field.sizes.is_empty()
            && field.shapes.len() == field.sizes.len()
            && field.sizes.repeated().is_some()
            && field.shapes.repeated().is_some()
        {
            RowLayout::Dense {
                shape: field.shapes[0].clone(),
                size: field.sizes[0],
            }
        } else if field.kind == "object"
            && field.dtype == "msgpack"
            && field.shapes.len() == field.sizes.len()
            && field.shapes.repeated().is_some_and(Vec::is_empty)
        {
            RowLayout::Object {
                sizes: field.sizes.into_vec(),
            }
        } else if field.kind == "tensor"
            && !field.shapes.is_empty()
            && !field.shapes[0].is_empty()
            && field.shapes.len() == field.sizes.len()
            && field
                .shapes
                .iter()
                .all(|shape| !shape.is_empty() && shape[1..] == field.shapes[0][1..])
        {
            RowLayout::Jagged {
                tail: field.shapes[0][1..].to_vec(),
                lengths: field.shapes.iter().map(|shape| shape[0]).collect(),
                sizes: field.sizes.into_vec(),
            }
        } else {
            RowLayout::Variable {
                shapes: field.shapes.into_vec(),
                sizes: field.sizes.into_vec(),
            }
        };
        Self {
            name: field.name,
            kind: field.kind,
            dtype: field.dtype,
            layout,
        }
    }

    pub fn into_field(self, rows: usize) -> crate::Result<Field> {
        let mut field = Field {
            name: self.name,
            kind: self.kind,
            dtype: self.dtype,
            shapes: RowValues::default(),
            sizes: RowValues::default(),
        };
        match self.layout {
            RowLayout::Dense { shape, size } => {
                if field.kind != "tensor" || rows == 0 {
                    return Err("dense layout requires tensor rows".into());
                }
                field.shapes = RowValues::Repeated {
                    value: shape,
                    count: rows,
                };
                field.sizes = RowValues::Repeated {
                    value: size,
                    count: rows,
                };
                field.validate_rows(rows)?;
            }
            RowLayout::Variable { shapes, sizes } => {
                field.shapes = shapes.into();
                field.sizes = sizes.into();
                field.validate_rows(rows)?;
            }
            RowLayout::Jagged {
                tail,
                lengths,
                sizes,
            } => {
                if field.kind != "tensor" || tail.len() >= 32 || lengths.len() != rows {
                    return Err("invalid jagged layout".into());
                }
                field.shapes = lengths
                    .into_iter()
                    .map(|length| {
                        std::iter::once(length)
                            .chain(tail.iter().copied())
                            .collect()
                    })
                    .collect::<Vec<Vec<usize>>>()
                    .into();
                field.sizes = sizes.into();
                // Never infer valid byte lengths from a claimed compact shape.
                // Use the same overflow/dtype/row validation as the full form.
                field.validate_rows(rows)?;
            }
            RowLayout::Object { sizes } => {
                if field.kind != "object" || field.dtype != "msgpack" {
                    return Err("object layout requires MessagePack objects".into());
                }
                field.shapes = RowValues::Repeated {
                    value: vec![],
                    count: rows,
                };
                field.sizes = sizes.into();
                field.validate_rows(rows)?;
            }
        }
        Ok(field)
    }
}

impl Field {
    pub fn validate_rows(&self, count: usize) -> crate::Result<usize> {
        if self.sizes.len() != count || self.shapes.len() != count {
            return Err("field row count mismatch".into());
        }
        if count == 0 {
            return Ok(0);
        }
        if let (Some(shape), Some(size)) = (self.shapes.repeated(), self.sizes.repeated()) {
            self.validate_row(shape, *size)?;
            return size
                .checked_mul(count)
                .ok_or("field byte length overflow".into());
        }
        let total = self
            .sizes
            .iter()
            .try_fold(0usize, |n, size| n.checked_add(*size))
            .ok_or("field byte length overflow")?;
        for (shape, size) in self.shapes.iter().zip(self.sizes.iter()) {
            self.validate_row(shape, *size)?;
        }
        Ok(total)
    }

    fn validate_row(&self, shape: &[usize], size: usize) -> crate::Result<()> {
        if self.kind == "object" && self.dtype == "msgpack" && shape.is_empty() {
            return Ok(());
        }
        let width = match self.dtype.as_str() {
            "bool" | "uint8" | "int8" => 1,
            "float16" | "bfloat16" | "int16" => 2,
            "float32" | "int32" => 4,
            "float64" | "int64" | "complex64" => 8,
            "complex128" => 16,
            _ => return Err("unsupported dtype".into()),
        };
        if self.kind != "tensor"
            || shape.len() > 32
            || shape
                .iter()
                .try_fold(width, |n: usize, dim| n.checked_mul(*dim))
                != Some(size)
        {
            return Err("invalid tensor shape/byte length".into());
        }
        Ok(())
    }
}

/// Rows from an immutable source snapshot and their positions in one reply.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ReadSource {
    pub partition: String,
    pub token: String,
    pub rows: Vec<usize>,
    pub positions: Vec<usize>,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct Request {
    pub version: u32,
    pub op: String,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub prepare_transport: bool,
    #[serde(default)]
    pub partition: String,
    #[serde(default)]
    pub keys: Vec<String>,
    #[serde(default)]
    pub fields: Vec<Field>,
    pub select_fields: Option<Vec<String>>,
    pub tags: Option<Vec<Value>>,
    pub callback: Option<Value>,
    pub held: Option<std::collections::BTreeMap<String, Vec<bool>>>,
    pub path: Option<String>,
    pub capacity: Option<usize>,
    pub parser_args: Option<Vec<Value>>,
    #[serde(default = "default_finalize")]
    pub finalize: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub compact_fields: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub read_lease: Option<String>,
    // Snapshot positions disambiguate repeated keys without reading a newer version.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub read_rows: Option<std::ops::Range<usize>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub read_sources: Vec<ReadSource>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trace: Option<crate::trace::Context>,
}

fn default_finalize() -> bool {
    true
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ErrorCode {
    MissingData,
    IncompatibleLayout,
}

impl ErrorCode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::MissingData => "missing_data",
            Self::IncompatibleLayout => "incompatible_layout",
        }
    }
}

#[derive(Debug)]
pub struct Rejection {
    pub code: Option<ErrorCode>,
    pub message: String,
}

impl Rejection {
    pub fn new(code: ErrorCode, message: impl Into<String>) -> Self {
        Self {
            code: Some(code),
            message: message.into(),
        }
    }
}

impl From<String> for Rejection {
    fn from(message: String) -> Self {
        Self {
            code: None,
            message,
        }
    }
}

impl From<&str> for Rejection {
    fn from(message: &str) -> Self {
        message.to_string().into()
    }
}

#[derive(Deserialize, Serialize)]
pub struct Response {
    pub error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error_code: Option<ErrorCode>,
    pub keys: Vec<String>,
    pub fields: Vec<Field>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub columns: Vec<ColumnLayout>,
    pub tags: Vec<Value>,
    pub data: Value,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub read_groups: Vec<crate::read_plan::ReadGroup>,
}

impl Default for Response {
    fn default() -> Self {
        Self {
            error: None,
            error_code: None,
            keys: vec![],
            fields: vec![],
            columns: vec![],
            tags: vec![],
            data: Value::Nil,
            read_groups: vec![],
        }
    }
}

impl Response {
    pub fn rejection(&self) -> Option<Rejection> {
        self.error.as_ref().map(|message| Rejection {
            code: self.error_code,
            message: message.clone(),
        })
    }
    pub fn compact(&mut self) {
        self.columns = std::mem::take(&mut self.fields)
            .into_iter()
            .map(ColumnLayout::from_field)
            .collect();
    }

    pub fn expand(&mut self, rows: usize) -> crate::Result<()> {
        if self.columns.is_empty() {
            return Ok(());
        }
        if !self.fields.is_empty() || self.keys.len() != rows || self.columns.len() >= MAX_FRAMES {
            return Err("invalid compact response layout".into());
        }
        self.fields = std::mem::take(&mut self.columns)
            .into_iter()
            .map(|c| c.into_field(rows))
            .collect::<crate::Result<_>>()?;
        Ok(())
    }
}

pub fn reply<T: From<Vec<u8>>>(response: Response, mut payload: Vec<T>) -> Vec<T> {
    let span = crate::trace::Span::new("protocol.response_encode", 0);
    payload.insert(
        0,
        rmp_serde::to_vec_named(&response)
            .expect("response types are serializable")
            .into(),
    );
    span.finish(0);
    payload
}

pub fn error<T: From<Vec<u8>>>(error: impl Into<Rejection>) -> Vec<T> {
    let error = error.into();
    reply(
        Response {
            error: Some(error.message),
            error_code: error.code,
            ..Default::default()
        },
        vec![],
    )
}

pub fn validate_packet<T: AsRef<[u8]>>(packet: &[T]) -> crate::Result<()> {
    validate_lengths(
        packet.len(),
        packet.iter().map(|frame| frame.as_ref().len()),
    )
}

pub fn validate_request_payload<T: AsRef<[u8]>>(
    request: &Request,
    payload: &[T],
) -> crate::Result<()> {
    let header = rmp_serde::to_vec_named(request).map_err(|e| e.to_string())?;
    validate_lengths(
        payload.len() + 1,
        std::iter::once(header.len()).chain(payload.iter().map(|b| b.as_ref().len())),
    )
}

pub(crate) fn validate_lengths(
    count: usize,
    mut lengths: impl Iterator<Item = usize>,
) -> crate::Result<()> {
    if count == 0 || count > MAX_FRAMES {
        return Err("invalid frame count".into());
    }
    let total = lengths.try_fold(0usize, |size, length| size.checked_add(length));
    if total.is_none_or(|size| size > MAX_BYTES) {
        return Err("message exceeds 256 MiB limit".into());
    }
    Ok(())
}

pub fn map(items: impl IntoIterator<Item = (String, Value)>) -> Value {
    Value::Map(
        items
            .into_iter()
            .map(|(k, v)| (Value::from(k), v))
            .collect(),
    )
}

pub fn strings(items: impl IntoIterator<Item = String>) -> Value {
    Value::Array(items.into_iter().map(Value::from).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tensor(shapes: Vec<Vec<usize>>, sizes: Vec<usize>) -> Field {
        Field {
            name: "x".into(),
            kind: "tensor".into(),
            dtype: "uint8".into(),
            shapes: shapes.into(),
            sizes: sizes.into(),
        }
    }

    #[test]
    fn compact_roundtrip_preserves_dense_empty_ragged_and_object_rows() {
        for field in [
            tensor(vec![vec![4]; 9], vec![4; 9]),
            tensor(vec![vec![0, 3]; 9], vec![0; 9]),
            tensor(vec![vec![0], vec![3], vec![1]], vec![0, 3, 1]),
            Field {
                name: "o".into(),
                kind: "object".into(),
                dtype: "msgpack".into(),
                shapes: vec![vec![]; 2].into(),
                sizes: vec![1, 3].into(),
            },
        ] {
            let encoded =
                rmp_serde::to_vec_named(&ColumnLayout::from_field(field.clone())).unwrap();
            let column: ColumnLayout = rmp_serde::from_slice(&encoded).unwrap();
            assert_eq!(column.into_field(field.sizes.len()).unwrap(), field);
        }
    }

    #[test]
    fn dense_native_layout_stays_compact_and_checks_whole_column_overflow() {
        let column = ColumnLayout {
            name: "x".into(),
            kind: "tensor".into(),
            dtype: "float32".into(),
            layout: RowLayout::Dense {
                shape: vec![4, 8],
                size: 128,
            },
        };
        let field = column.clone().into_field(1_000_000).unwrap();
        assert_eq!(field.validate_rows(1_000_000).unwrap(), 128_000_000);
        assert!(std::ptr::eq(&field.shapes[0], &field.shapes[999_999]));
        assert!(std::ptr::eq(&field.sizes[0], &field.sizes[999_999]));
        assert!(column.into_field(usize::MAX / 128 + 1).is_err());
        assert!(field.validate_rows(999_999).is_err());
        let selected = field.shapes.select(&[999_999, 0, 0]);
        assert_eq!(selected.into_vec(), vec![vec![4, 8]; 3]);
    }

    #[test]
    fn object_layout_omits_shapes_without_sanitizing_invalid_metadata() {
        let field = Field {
            name: "objects".into(),
            kind: "object".into(),
            dtype: "msgpack".into(),
            shapes: RowValues::Repeated {
                value: vec![],
                count: 3,
            },
            sizes: vec![1, 4096, 2].into(),
        };
        let layout = ColumnLayout::from_field(field.clone());
        assert!(matches!(&layout.layout, RowLayout::Object { .. }));
        assert_eq!(layout.clone().into_field(3).unwrap(), field);
        assert!(layout.clone().into_field(2).is_err());
        let mut wrong_kind = layout;
        wrong_kind.kind = "tensor".into();
        assert!(wrong_kind.into_field(3).is_err());
        let mut invalid = field;
        invalid.shapes = vec![vec![1]; 3].into();
        let invalid = ColumnLayout::from_field(invalid);
        assert!(matches!(&invalid.layout, RowLayout::Variable { .. }));
        assert!(invalid.into_field(3).is_err());
    }

    #[test]
    fn jagged_layout_keeps_zero_tail_lengths_and_validates_full_rows() {
        for tail in [vec![], vec![3], vec![0, 2]] {
            let lengths = [0, 3, 1];
            let shapes = lengths
                .iter()
                .map(|&n| std::iter::once(n).chain(tail.iter().copied()).collect())
                .collect();
            let sizes = lengths
                .iter()
                .map(|n| n * tail.iter().product::<usize>())
                .collect();
            let field = tensor(shapes, sizes);
            let layout = ColumnLayout::from_field(field.clone());
            assert!(matches!(&layout.layout, RowLayout::Jagged { .. }));
            assert_eq!(layout.clone().into_field(3).unwrap(), field);
            assert!(layout.clone().into_field(2).is_err());
            let mut invalid = layout.clone();
            if let RowLayout::Jagged { sizes, .. } = &mut invalid.layout {
                sizes[1] += 1;
            }
            assert!(invalid.into_field(3).is_err());
            let mut invalid = layout;
            invalid.kind = "object".into();
            assert!(invalid.into_field(3).is_err());
        }
        let variable = tensor(vec![vec![1, 2], vec![1, 3]], vec![2, 3]);
        assert!(matches!(
            ColumnLayout::from_field(variable).layout,
            RowLayout::Variable { .. }
        ));
        let invalid = tensor(vec![vec![usize::MAX, 2], vec![1, 2]], vec![0, 2]);
        assert!(ColumnLayout::from_field(invalid).into_field(2).is_err());
    }

    #[test]
    fn compact_metadata_cannot_authorize_invalid_shapes_or_lengths() {
        let bad = tensor(vec![vec![4]], vec![3]);
        assert!(ColumnLayout::from_field(bad).into_field(20).is_err());
        let field = tensor(vec![vec![2]], vec![2]);
        assert!(
            ColumnLayout::from_field(field)
                .into_field(usize::MAX)
                .is_err()
        );
        let variable = tensor(vec![vec![1], vec![2]], vec![1, 2]);
        assert!(ColumnLayout::from_field(variable).into_field(3).is_err());
        let mut response = Response {
            keys: vec!["key".into()],
            fields: vec![tensor(vec![vec![1]], vec![1])],
            columns: vec![ColumnLayout::from_field(tensor(vec![vec![1]], vec![1]))],
            ..Default::default()
        };
        assert!(response.expand(1).is_err());
        response.fields.clear();
        assert!(response.expand(2).is_err());
    }
}
