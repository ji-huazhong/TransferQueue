// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

//! Bounded MessagePack string columns at the Python ownership boundary.
//!
//! Inputs retain immutable Python strings, never a borrowed mutable container.
//! Encoding owns one requested chunk. Only retained immutable strings may be
//! read by scoped copy workers while the calling thread is detached.
use crate::copy_executor::{CopyExecutor, CopyPlan};
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
    types::{PyList, PyString},
};
use rayon::prelude::*;
use std::mem::MaybeUninit;

// Conservative scheduling grain, not a wire/API limit. Smaller rows retain
// CPython's fused decoder because per-row pool plans cost more than their copy.
// The local grain probe regressed at 4 KiB/row and improved at 8 KiB/row;
// this is an amortization policy, NOT a portable claim about optimal hardware.
// Evidence and fallback/ABI tradeoffs: docs/design/pooled-string-materialization.md.
const PARALLEL_STRING_MIN: usize = 8 * 1024;
const PARALLEL_COLUMN_MIN: usize = 256 * 1024;
// Bound speculative ASCII storage for non-ASCII inputs, independently of the
// complete column size. This is temporary host memory, not a wire size limit.
const SPECULATIVE_TILE_BYTES: usize = 64 * 1024 * 1024;

fn header(length: usize) -> PyResult<([u8; 5], usize)> {
    let mut bytes = [0u8; 5];
    let count = if length < 32 {
        bytes[0] = 0xa0 | length as u8;
        1
    } else if let Ok(value) = u8::try_from(length) {
        bytes[..2].copy_from_slice(&[0xd9, value]);
        2
    } else if let Ok(value) = u16::try_from(length) {
        bytes[0] = 0xda;
        bytes[1..3].copy_from_slice(&value.to_be_bytes());
        3
    } else {
        let value = u32::try_from(length)
            .map_err(|_| PyValueError::new_err("MessagePack string exceeds u32 length"))?;
        bytes[0] = 0xdb;
        bytes[1..5].copy_from_slice(&value.to_be_bytes());
        5
    };
    Ok((bytes, count))
}

#[pyclass(frozen, name = "_StringColumn")]
pub struct StringColumn {
    values: Vec<Py<PyString>>,
    sizes: Vec<usize>,
    offsets: Vec<usize>,
}

/// A chunk-bounded logical frame. Only immutable str owners and row bounds are
/// retained; encoded payload is copied straight into the routing snapshot.
#[pyclass(frozen, name = "_StringChunk")]
pub struct StringChunk {
    column: Py<StringColumn>,
    start: usize,
    stop: usize,
    pub(crate) length: usize,
}

#[pymethods]
impl StringChunk {
    fn __len__(&self) -> usize {
        self.length
    }
}

pub type StringRow<'a> = (([u8; 5], usize), &'a [u8]);

impl StringChunk {
    pub fn rows<'a>(&'a self, py: Python<'a>) -> PyResult<Vec<StringRow<'a>>> {
        self.column.get().values[self.start..self.stop]
            .iter()
            .map(|value| {
                let bytes = value.bind(py).to_str()?.as_bytes();
                Ok((header(bytes.len())?, bytes))
            })
            .collect()
    }
}

#[pymethods]
impl StringColumn {
    fn chunk(slf: PyRef<'_, Self>, start: usize, stop: usize) -> PyResult<StringChunk> {
        let length = slf.encoded_length(start, stop)?;
        Ok(StringChunk {
            column: slf.into(),
            start,
            stop,
            length,
        })
    }

    #[new]
    fn new(py: Python<'_>, values: Vec<Py<PyString>>) -> PyResult<Self> {
        let mut span = crate::trace::Span::new("strings.prepare", 0);
        let mut sizes = Vec::with_capacity(values.len());
        let mut offsets = vec![0usize];
        for value in &values {
            let length = value.bind(py).to_str()?.len();
            let size = length
                .checked_add(header(length)?.1)
                .ok_or_else(|| PyValueError::new_err("encoded string size overflow"))?;
            offsets.push(
                offsets
                    .last()
                    .unwrap()
                    .checked_add(size)
                    .ok_or_else(|| PyValueError::new_err("encoded column size overflow"))?,
            );
            sizes.push(size);
        }
        span.set_bytes(*offsets.last().unwrap() as u64);
        Ok(Self {
            values,
            sizes,
            offsets,
        })
    }

    fn sizes(&self) -> Vec<usize> {
        self.sizes.clone()
    }

    fn encode<'py>(
        &self,
        py: Python<'py>,
        start: usize,
        stop: usize,
    ) -> PyResult<Bound<'py, PyArray1<u8>>> {
        let length = self.encoded_length(start, stop)?;
        let _span = crate::trace::Span::new("strings.encode.serial", length as u64);
        let mut encoded = Vec::with_capacity(length);
        for value in &self.values[start..stop] {
            let bytes = value.bind(py).to_str()?.as_bytes();
            let (prefix, count) = header(bytes.len())?;
            encoded.extend_from_slice(&prefix[..count]);
            encoded.extend_from_slice(bytes);
        }
        // NumPy takes the Vec allocation. The existing request snapshot still
        // owns network inputs; no temporary per-row bytes or column join.
        Ok(encoded.into_pyarray(py))
    }
}

impl StringColumn {
    pub(crate) fn lengths(&self) -> &[usize] {
        &self.sizes
    }

    pub(crate) fn total_length(&self) -> usize {
        *self.offsets.last().unwrap()
    }

    pub(crate) fn rows<'a>(
        &'a self,
        py: Python<'a>,
        range: std::ops::Range<usize>,
    ) -> PyResult<Vec<StringRow<'a>>> {
        self.encoded_length(range.start, range.end)?;
        self.values[range]
            .iter()
            .map(|value| {
                let bytes = value.bind(py).to_str()?.as_bytes();
                Ok((header(bytes.len())?, bytes))
            })
            .collect()
    }

    fn encoded_length(&self, start: usize, stop: usize) -> PyResult<usize> {
        if start > stop || stop > self.values.len() {
            return Err(PyValueError::new_err("invalid string column row range"));
        }
        let length = self.offsets[stop] - self.offsets[start];
        if length > crate::protocol::MAX_BYTES / 2 {
            return Err(PyValueError::new_err(
                "string column chunk exceeds payload limit",
            ));
        }
        Ok(length)
    }
}

/// Encode all string fields in one admitted chunk with the client's existing
/// byte-balanced copy pool. Sources and headers remain borrowed until join.
pub fn encode_columns<'py>(
    py: Python<'py>,
    columns: Vec<PyRef<'py, StringColumn>>,
    start: usize,
    stop: usize,
    copies: &CopyExecutor,
) -> PyResult<Vec<Bound<'py, PyArray1<u8>>>> {
    let planning = crate::trace::Span::new("strings.encode.plan", 0);
    let lengths = columns
        .iter()
        .map(|column| column.encoded_length(start, stop))
        .collect::<PyResult<Vec<_>>>()?;
    let total = lengths
        .iter()
        .try_fold(0usize, |sum, &length| sum.checked_add(length))
        .filter(|&total| total <= crate::protocol::MAX_BYTES / 2)
        .ok_or_else(|| PyValueError::new_err("string column chunk exceeds payload limit"))?;
    let rows = columns
        .iter()
        .map(|column| {
            column.values[start..stop]
                .iter()
                .map(|value| {
                    let bytes = value.bind(py).to_str()?.as_bytes();
                    Ok((header(bytes.len())?, bytes))
                })
                .collect::<PyResult<Vec<_>>>()
        })
        .collect::<PyResult<Vec<_>>>()?;
    let plans = rows
        .iter()
        .map(|rows| {
            CopyPlan::new(
                rows.iter()
                    .flat_map(|((prefix, count), bytes)| [&prefix[..*count], *bytes])
                    .collect(),
            )
        })
        .collect::<crate::Result<Vec<_>>>()
        .map_err(PyValueError::new_err)?;
    planning.finish(0);
    let allocation = crate::trace::Span::new("strings.encode.allocate", total as u64);
    let mut output = lengths
        .into_iter()
        .map(Vec::with_capacity)
        .collect::<Vec<_>>();
    allocation.finish(0);
    let execution = crate::trace::Span::new("strings.encode.execute", total as u64);
    // PyString owns immutable UTF-8 storage; columns retains strong references
    // and cannot be mutably borrowed. Workers touch only byte slices and private
    // Vec spare capacity, never Python APIs. Scoped copy joins before owners or
    // headers are dropped, on success and unwind. Mutable ndarray/Tensor inputs
    // are never accepted here. Output lengths are published only after join.
    py.detach(|| copies.copy_owned(&mut output, &plans, "strings.encode.copy"))
        .map_err(PyRuntimeError::new_err)?;
    execution.finish(0);
    let _publish = crate::trace::Span::new("strings.encode.publish", total as u64);
    Ok(output
        .into_iter()
        .map(|bytes| bytes.into_pyarray(py))
        .collect())
}

fn string_payload(bytes: &[u8]) -> Option<&[u8]> {
    let (size, skip) = match *bytes.first()? {
        0xa0..=0xbf => ((bytes[0] & 0x1f) as usize, 1),
        0xd9 => (*bytes.get(1)? as usize, 2),
        0xda => (
            u16::from_be_bytes(bytes.get(1..3)?.try_into().ok()?) as usize,
            3,
        ),
        0xdb => (
            u32::from_be_bytes(bytes.get(1..5)?.try_into().ok()?) as usize,
            5,
        ),
        _ => return None,
    };
    let payload = bytes.get(skip..)?;
    (payload.len() == size).then_some(payload)
}

#[pyfunction]
pub fn decode_strings<'py>(
    py: Python<'py>,
    input: PyReadonlyArray1<'py, u8>,
    sizes: Vec<usize>,
) -> PyResult<Option<Bound<'py, PyList>>> {
    decode_column(py, input, sizes, None)
}

pub fn decode_column<'py>(
    py: Python<'py>,
    input: PyReadonlyArray1<'py, u8>,
    sizes: Vec<usize>,
    copies: Option<&CopyExecutor>,
) -> PyResult<Option<Bound<'py, PyList>>> {
    let bytes = input.as_slice()?;
    let validation = crate::trace::Span::new("strings.decode.frame", bytes.len() as u64);
    let mut rows = Vec::with_capacity(sizes.len());
    let mut offset = 0usize;
    for size in sizes {
        let end = offset
            .checked_add(size)
            .filter(|&end| end <= bytes.len())
            .ok_or_else(|| PyValueError::new_err("invalid object column byte lengths"))?;
        let Some(row) = string_payload(&bytes[offset..end]) else {
            // Generic objects and malformed MessagePack retain the existing
            // decoder's semantics and error classes, without partial output.
            return Ok(None);
        };
        rows.push(row);
        offset = end;
    }
    if offset != bytes.len() {
        return Err(PyValueError::new_err("invalid object column byte lengths"));
    }
    validation.finish(0);
    let _materialize = crate::trace::Span::new("strings.decode.materialize", bytes.len() as u64);
    // Amortize planning/pool handoff on byte volume, independently of workload,
    // row names, topology or NIC count. Count only sufficiently large rows:
    // many tiny strings must not trigger the pool merely by adding up to a large
    // column. The column grain also amortizes two pool handoffs. A codec used
    // without an owning Client (e.g. a parser callback) reuses the same frame
    // checks and strict decoder, without allocating a transient thread pool.
    let eligible: usize = rows
        .iter()
        .filter(|row| row.len() >= PARALLEL_STRING_MIN)
        .map(|row| row.len())
        .sum();
    if let Some(copies) = copies.filter(|_| eligible >= PARALLEL_COLUMN_MIN) {
        return materialize_pooled(py, &rows, copies).map(Some);
    }
    let output = PyList::empty(py);
    for row in rows {
        output.append(decode_utf8(py, row)?)?;
    }
    Ok(Some(output))
}

fn decode_utf8<'py>(py: Python<'py>, row: &[u8]) -> PyResult<Bound<'py, PyAny>> {
    // SAFETY: public CPython API, GIL held, initialized input retained by the
    // caller. Strict decoding preserves error type/offset and independent str.
    unsafe {
        Bound::from_owned_ptr_or_err(
            py,
            pyo3::ffi::PyUnicode_DecodeUTF8(
                row.as_ptr().cast(),
                row.len()
                    .try_into()
                    .map_err(|_| PyValueError::new_err("string too large"))?,
                std::ptr::null(),
            ),
        )
    }
}

/// Construct ordinary Python strings without publishing partially filled data.
/// The calling thread RETAINS the GIL through scan, allocation, copy and join.
/// This also retains the existing mutable ndarray read boundary: unlike PUT's
/// immutable string encoder, this function must never detach borrowed input.
fn materialize_pooled<'py>(
    py: Python<'py>,
    rows: &[&[u8]],
    copies: &CopyExecutor,
) -> PyResult<Bound<'py, PyList>> {
    let mut output = Vec::with_capacity(rows.len());
    let mut start = 0;
    while start < rows.len() {
        let mut stop = start + 1;
        let mut bytes = rows[start].len();
        while stop < rows.len() && rows[stop].len() <= SPECULATIVE_TILE_BYTES.saturating_sub(bytes)
        {
            bytes += rows[stop].len();
            stop += 1;
        }
        let tile = &rows[start..stop];
        let eligible = tile
            .iter()
            .filter(|row| row.len() >= PARALLEL_STRING_MIN)
            .count();
        // A few giant rows need byte-balanced copies. Keep the classified path
        // rather than assigning a giant row to just one worker. It also avoids
        // speculative allocations larger than the transient memory cap.
        let owners = if bytes > SPECULATIVE_TILE_BYTES || eligible < copies.limit() {
            materialize_classified(py, tile, copies)?
        } else {
            materialize_tile(py, tile, copies)?
        };
        output.extend(owners);
        start = stop;
    }
    let _publish = crate::trace::Span::new(
        "strings.decode.publish",
        rows.iter().map(|row| row.len() as u64).sum(),
    );
    PyList::new(py, output)
}

/// Allocate private candidates, then classify and fill each row while it is
/// local to one worker. No non-ASCII candidate is ever published as a str.
/// The GIL/input/owner guarantees of materialize_pooled still apply here.
fn materialize_tile<'py>(
    py: Python<'py>,
    rows: &[&[u8]],
    copies: &CopyExecutor,
) -> PyResult<Vec<Bound<'py, PyAny>>> {
    let total: usize = rows.iter().map(|row| row.len()).sum();
    let allocation = crate::trace::Span::new("strings.decode.allocate", total as u64);
    let mut owners: Vec<Option<Bound<'py, PyAny>>> = Vec::with_capacity(rows.len());
    let mut destinations = Vec::new();
    let mut indices = Vec::new();
    for (index, row) in rows.iter().enumerate() {
        if row.len() < PARALLEL_STRING_MIN {
            owners.push(None);
            continue;
        }
        let length = row
            .len()
            .try_into()
            .map_err(|_| PyValueError::new_err("string too large"))?;
        // SAFETY: a fresh, private allocation with a CPython-initialized header
        // and terminator. Its content stays unobserved until ASCII validation
        // and complete filling. Failed candidates are only decref'd.
        let owner = unsafe {
            Bound::<PyAny>::from_owned_ptr_or_err(py, pyo3::ffi::PyUnicode_New(length, 127))?
        };
        let destination = unsafe {
            std::slice::from_raw_parts_mut(
                pyo3::ffi::PyUnicode_1BYTE_DATA(owner.as_ptr()).cast::<MaybeUninit<u8>>(),
                row.len(),
            )
        };
        owners.push(Some(owner));
        destinations.push(destination);
        indices.push(index);
    }
    allocation.finish(0);
    let execution = crate::trace::Span::new("strings.decode.classify_copy", total as u64);
    let mut ascii = vec![false; indices.len()];
    let grain = indices.len().div_ceil(copies.limit()).max(1);
    let context = crate::trace::context();
    copies
        .run(|| {
            destinations
                .par_chunks_mut(grain)
                .zip(indices.par_chunks(grain))
                .zip(ascii.par_chunks_mut(grain))
                .for_each(|((destinations, indices), flags)| {
                    let _context = crate::trace::enter(context);
                    let mut span =
                        crate::trace::Span::new("strings.decode.classify_copy_worker", 0);
                    let mut copied = 0;
                    for ((destination, &index), flag) in
                        destinations.iter_mut().zip(indices).zip(flags)
                    {
                        let row = rows[index];
                        *flag = row.is_ascii();
                        if *flag {
                            // SAFETY: the candidate owns an exclusive destination
                            // with exactly row.len() bytes; immutable input cannot
                            // alias this fresh allocation. Workers call no Python.
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    row.as_ptr(),
                                    destination.as_mut_ptr().cast(),
                                    row.len(),
                                );
                            }
                            copied += row.len();
                        }
                    }
                    span.set_bytes(copied as u64);
                });
        })
        .map_err(PyRuntimeError::new_err)?;
    execution.finish(0);
    drop(destinations); // All workers joined before any candidate is released.
    for (&index, valid) in indices.iter().zip(ascii) {
        if !valid {
            owners[index] = None;
        }
    }
    let fallback_bytes = rows
        .iter()
        .zip(&owners)
        .filter(|(_, owner)| owner.is_none())
        .map(|(row, _)| row.len() as u64)
        .sum();
    let _fallback = crate::trace::Span::new("strings.decode.fallback", fallback_bytes);
    // Strict decoders run in original row order, including short inputs. This
    // preserves the first Unicode error even if a later row was classified
    // earlier. No partial result list escapes on any failure.
    rows.iter()
        .zip(owners)
        .map(|(row, owner)| owner.map_or_else(|| decode_utf8(py, row), Ok))
        .collect()
}

fn materialize_classified<'py>(
    py: Python<'py>,
    rows: &[&[u8]],
    copies: &CopyExecutor,
) -> PyResult<Vec<Bound<'py, PyAny>>> {
    let total: usize = rows.iter().map(|row| row.len()).sum();
    let classification = crate::trace::Span::new("strings.decode.classify", total as u64);
    let ascii: Vec<bool> = copies
        .run(|| {
            rows.par_iter()
                .map(|row| row.len() >= PARALLEL_STRING_MIN && row.is_ascii())
                .collect()
        })
        .map_err(PyRuntimeError::new_err)?;
    classification.finish(0);

    let allocation = crate::trace::Span::new("strings.decode.allocate", total as u64);
    let mut owners = Vec::with_capacity(rows.len());
    let mut destinations = Vec::new();
    let mut plans = Vec::new();
    for (row, ascii) in rows.iter().zip(ascii) {
        if !ascii {
            // This includes both short ASCII rows (scheduling cost) and genuine
            // non-ASCII rows (representation/correctness). UTF-8 byte length is
            // not a codepoint count for non-ASCII: copying those bytes into a
            // 1-byte Unicode object would be invalid. Do not generalize the
            // parallel branch without a validated Unicode representation plan.
            // Empty strings may be shared singletons: never obtain a writable
            // view of them. Non-ASCII retains strict CPython decoding verbatim.
            owners.push(decode_utf8(py, row)?);
            continue;
        }
        let length = row
            .len()
            .try_into()
            .map_err(|_| PyValueError::new_err("string too large"))?;
        // SAFETY: ASCII was checked, so codepoint count == byte count and max
        // char 127 chooses the canonical compact representation. For nonempty
        // inputs PyUnicode_New gives a fresh, unhashed, uninterned allocation.
        // We retain its only owner, never expose it to Python or call APIs that
        // inspect content until copy joins. The terminator is initialized by
        // CPython; the slice excludes it. No Python APIs run in copy workers.
        let owner = unsafe {
            Bound::<PyAny>::from_owned_ptr_or_err(py, pyo3::ffi::PyUnicode_New(length, 127))?
        };
        let destination = unsafe {
            std::slice::from_raw_parts_mut(
                pyo3::ffi::PyUnicode_1BYTE_DATA(owner.as_ptr()).cast::<MaybeUninit<u8>>(),
                row.len(),
            )
        };
        destinations.push(destination);
        plans.push(CopyPlan::new(vec![row]).map_err(PyValueError::new_err)?);
        owners.push(owner);
    }
    allocation.finish(0);
    // CopyExecutor joins on success/error/unwind. On failure private strings
    // are only decref'd, never hashed/read/published. The Vec of owners outlives
    // every destination borrow, including the pool's synchronous join.
    let execution = crate::trace::Span::new("strings.decode.execute", total as u64);
    copies
        .copy(destinations, &plans, "strings.decode.copy")
        .map_err(PyRuntimeError::new_err)?;
    execution.finish(0);
    Ok(owners)
}
