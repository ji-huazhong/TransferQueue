// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

use numpy::{
    IntoPyArray, PyArray1, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    ndarray::{ArrayView1, ShapeBuilder, s},
};
use pyo3::prelude::*;
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    types::{PyBytes, PyCapsule},
};
use std::{
    mem::ManuallyDrop,
    sync::{Arc, Mutex},
    time::Duration,
};

fn output_view(
    py: Python<'_>,
    bytes: crate::output_allocation::OutputColumn,
) -> PyResult<Py<PyAny>> {
    let pointer = bytes.as_ptr();
    let length = bytes.len();
    bytes.trace_release();
    let owner = PyCapsule::new(py, bytes, None)?;
    // SAFETY: The capsule owns the stable allocation, including an empty column.
    // The temporary view expires before Python can write; NumPy retains the
    // capsule as its base. Neither Rust nor Python can resize the allocation.
    // No Rust byte view or active writer survives publication. Registration
    // handles currently leave before publication; only lifetime can be shared.
    // ndarray defaults an empty view to stride zero; keep the original packed
    // byte stride so Torch can reinterpret even an empty column's dtype.
    let view = unsafe { ArrayView1::from_shape_ptr(length.strides(1), pointer) };
    Ok(
        unsafe { PyArray1::borrow_from_array(&view, owner.into_any()) }
            .unbind()
            .into_any(),
    )
}

// Transfer each sealed column once. Decoded objects can release their encoded
// bytes without waiting for the other columns; Tensor views retain their owner.
#[pyclass]
struct OutputColumns {
    columns: std::vec::IntoIter<crate::output_allocation::OutputColumn>,
}

#[pymethods]
impl OutputColumns {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(&mut self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        self.columns
            .next()
            .map(|column| output_view(py, column))
            .transpose()
    }
}

pub fn read_rows(
    request: &crate::protocol::Request,
    snapshots: Vec<Vec<crate::simple_storage::ColumnReadLease>>,
) -> crate::Result<Vec<u8>> {
    Python::attach(|py| -> PyResult<Vec<u8>> {
        let mut schema = Vec::new();
        let mut payload = Vec::new();
        for columns in snapshots {
            let mut fields = Vec::new();
            let mut frames = Vec::new();
            for column in columns {
                let (field, bytes) = column.into_frame(None);
                fields.push(field);
                frames.push(bytes.into_owned().into_pyarray(py));
            }
            schema.push(fields);
            payload.push(frames);
        }
        let schema =
            rmp_serde::to_vec_named(&schema).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let arguments = rmp_serde::to_vec(&request.parser_args)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let callback = request.callback.as_ref().and_then(|value| match value {
            rmpv::Value::Binary(bytes) => Some(PyBytes::new(py, bytes)),
            _ => None,
        });
        py.import("transfer_queue.rust.callbacks")?
            .getattr("read_rows")?
            .call1((
                PyBytes::new(py, &schema),
                payload,
                callback,
                PyBytes::new(py, &arguments),
            ))?
            .extract()
    })
    .map_err(|e| e.to_string())
}

fn callback_result(
    result: Bound<'_, PyAny>,
) -> PyResult<(Vec<crate::protocol::Field>, crate::protocol::Packet)> {
    let py = result.py();
    let (layout, frames): (Py<PyBytes>, Vec<Py<PyBytes>>) = result.extract()?;
    let layout = rmp_serde::from_slice(layout.bind(py).as_bytes())
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let frames = frames
        .iter()
        .map(|frame| frame.bind(py).as_bytes().to_vec())
        .collect();
    Ok((layout, frames))
}

pub fn parse_values(
    request: &crate::protocol::Request,
    payload: crate::protocol::Packet,
    reading: bool,
) -> crate::Result<(Vec<crate::protocol::Field>, crate::protocol::Packet)> {
    let Some(rmpv::Value::Binary(callback)) = &request.callback else {
        return Err("parser requires a serialized callback".into());
    };
    let fields = rmp_serde::to_vec_named(&request.fields).map_err(|e| e.to_string())?;
    let args = rmp_serde::to_vec(&request.parser_args).map_err(|e| e.to_string())?;
    Python::attach(|py| -> PyResult<_> {
        let payload: Vec<_> = payload
            .into_iter()
            .map(|bytes| bytes.into_pyarray(py))
            .collect();
        let result = py
            .import("transfer_queue.rust.callbacks")?
            .getattr("parse_values")?
            .call1((
                PyBytes::new(py, callback),
                PyBytes::new(py, &fields),
                payload,
                PyBytes::new(py, &args),
                reading,
                request.keys.len(),
            ))?;
        callback_result(result)
    })
    .map_err(|e| format!("data parser failed: {e}"))
}

pub fn merge_values(
    callback: &[u8],
    fields: &[crate::protocol::Field],
    payload: crate::protocol::Packet,
    previous_fields: &[crate::protocol::Field],
    previous_payload: crate::protocol::Packet,
    held: Vec<Vec<bool>>,
) -> crate::Result<(Vec<crate::protocol::Field>, crate::protocol::Packet)> {
    let fields = rmp_serde::to_vec_named(fields).map_err(|e| e.to_string())?;
    let previous_fields = rmp_serde::to_vec_named(previous_fields).map_err(|e| e.to_string())?;
    Python::attach(|py| -> PyResult<_> {
        let payload: Vec<_> = payload
            .into_iter()
            .map(|bytes| bytes.into_pyarray(py))
            .collect();
        let previous_payload: Vec<_> = previous_payload
            .into_iter()
            .map(|bytes| bytes.into_pyarray(py))
            .collect();
        let result = py
            .import("transfer_queue.rust.callbacks")?
            .getattr("merge_values")?
            .call1((
                PyBytes::new(py, callback),
                PyBytes::new(py, &fields),
                payload,
                PyBytes::new(py, &previous_fields),
                previous_payload,
                held,
            ))?;
        callback_result(result)
    })
    .map_err(|e| format!("merge callback failed: {e}"))
}

#[pyclass]
struct Client {
    inner: Arc<crate::routing::Client>,
}

#[pyclass(name = "_ChunkBudget")]
struct ChunkBudget {
    inner: Arc<crate::batch_budget::Budget>,
    capacity: usize,
}

#[pymethods]
impl ChunkBudget {
    #[new]
    fn new(capacity: usize, slots: usize, timeout: f64) -> PyResult<Self> {
        Ok(Self {
            inner: crate::batch_budget::Budget::new(capacity, slots, timeout)
                .map_err(PyValueError::new_err)?,
            capacity,
        })
    }

    fn reserve(&self, py: Python<'_>, weight: usize, wait: bool) -> PyResult<Option<ChunkPermit>> {
        self.inner
            .check_process()
            .map_err(PyRuntimeError::new_err)?;
        if weight > self.capacity {
            return Err(PyValueError::new_err(
                "chunk exceeds the client payload budget",
            ));
        }
        let mut permit = self
            .inner
            .reserve(weight, false)
            .map_err(PyRuntimeError::new_err)?;
        if permit.is_none() && wait {
            // Only a blocked producer detaches; the common try-reserve path
            // does not add a GIL release/reacquire for every prepared chunk.
            permit = py
                .detach(|| self.inner.reserve(weight, true))
                .map_err(PyRuntimeError::new_err)?;
        }
        Ok(permit.map(|permit| ChunkPermit {
            inner: Some(permit),
            pid: std::process::id(),
        }))
    }

    fn check_open(&self) -> PyResult<()> {
        self.inner.check_open().map_err(PyRuntimeError::new_err)
    }

    fn usage(&self) -> PyResult<(usize, usize)> {
        self.inner.usage().map_err(PyRuntimeError::new_err)
    }

    fn close(&self) -> bool {
        self.inner.close()
    }
}

#[pyclass(name = "_ChunkPermit")]
struct ChunkPermit {
    inner: Option<crate::batch_budget::Permit>,
    pid: u32,
}

#[pymethods]
impl ChunkPermit {
    fn release(&mut self) -> PyResult<()> {
        if self.pid != std::process::id() {
            return Err(PyRuntimeError::new_err(
                "chunk permit cannot be used after fork",
            ));
        }
        let permit = self.inner.take();
        drop(permit); // Idempotent; dropping the Python object also returns credit.
        Ok(())
    }
}

fn read_error(error: crate::output::ReadError) -> PyErr {
    match error {
        crate::output::ReadError::Invalid(error) => PyRuntimeError::new_err(error),
        crate::output::ReadError::Response(error) => PyValueError::new_err(error),
    }
}

#[derive(FromPyObject)]
enum InputFrame<'py> {
    Bytes(Bound<'py, PyBytes>),
    Array(PyReadonlyArray1<'py, u8>),
    Strings(PyRef<'py, crate::object_column::StringChunk>),
}

#[derive(FromPyObject)]
enum PutSource<'py> {
    Strings(PyRef<'py, crate::object_column::StringColumn>),
    Rows(PyReadonlyArray2<'py, u8>),
    Frame(InputFrame<'py>),
    Segments(Vec<PyReadonlyArray1<'py, u8>>),
}

// Keep array owners across network waits, never their read guards.
enum PutInput {
    Column(Py<PyAny>),
    Segments(Vec<Py<PyArray1<u8>>>),
}

impl PutSource<'_> {
    fn len(&self) -> PyResult<usize> {
        match self {
            Self::Strings(column) => Ok(column.total_length()),
            Self::Rows(array) => {
                let rows = array.as_array();
                if !rows.is_empty() && rows.strides()[1] != 1 {
                    return Err(PyValueError::new_err("put source rows must be contiguous"));
                }
                Ok(rows.len())
            }
            Self::Frame(frame) => Ok(frame.bytes()?.len()),
            Self::Segments(rows) => rows.iter().try_fold(0usize, |total, row| {
                let bytes = row
                    .as_slice()
                    .map_err(|error| PyValueError::new_err(error.to_string()))?;
                total
                    .checked_add(bytes.len())
                    .ok_or_else(|| PyValueError::new_err("put column size overflow"))
            }),
        }
    }
}

impl InputFrame<'_> {
    fn bytes(&self) -> PyResult<&[u8]> {
        match self {
            Self::Bytes(bytes) => Ok(bytes.as_bytes()),
            Self::Array(array) => array
                .as_slice()
                .map_err(|error| PyValueError::new_err(error.to_string())),
            Self::Strings(_) => Err(PyValueError::new_err("expected a contiguous frame")),
        }
    }
}

fn detach_request<T: Send, E: Send>(
    py: Python<'_>,
    call: impl FnOnce() -> std::result::Result<T, E> + Send,
) -> std::result::Result<T, E> {
    let released = crate::trace::Span::new("ffi.gil_released", 0);
    let (result, return_time) = py.detach(|| {
        let result = call();
        let now = if crate::trace::enabled() {
            crate::trace::now()
        } else {
            0
        };
        (result, now)
    });
    if return_time != 0 {
        crate::trace::record(
            "ffi.gil_reacquire",
            return_time,
            crate::trace::now().saturating_sub(return_time),
            0,
            0,
            [0; 4],
        );
    }
    released.finish(i32::from(result.is_err()));
    result
}

type ProfiledResponse = (Vec<Py<PyAny>>, Vec<(&'static str, f64)>);
type PutResult = (Py<PyBytes>, Vec<String>);

fn response_frames(py: Python<'_>, result: crate::protocol::Packet) -> Vec<Py<PyAny>> {
    let _output = crate::trace::Span::new(
        "ffi.output_views",
        result.iter().skip(1).map(|b| b.len() as u64).sum(),
    );
    result
        .into_iter()
        .enumerate()
        .map(|(index, frame)| {
            if index == 0 {
                PyBytes::new(py, &frame).unbind().into_any()
            } else {
                frame.into_pyarray(py).unbind().into_any()
            }
        })
        .collect()
}

struct SubmittedRequest {
    pending: crate::routing::PendingRequest,
    // Keep owners alive even when the caller releases its client facade.
    _client: Arc<crate::routing::Client>,
    context: crate::trace::Context,
}

#[pyclass(frozen, name = "_RequestTicket")]
struct RequestTicket {
    pid: u32,
    // An inherited or interpreter-finalization ticket must not join workers
    // which no longer exist or need a Python callback that cannot run.
    state: Mutex<Option<ManuallyDrop<SubmittedRequest>>>,
}

impl RequestTicket {
    fn check_process(&self) -> PyResult<()> {
        if self.pid != std::process::id() {
            return Err(PyRuntimeError::new_err("request cannot be used after fork"));
        }
        Ok(())
    }

    fn result_impl(&self, py: Python<'_>, profiling: bool) -> PyResult<ProfiledResponse> {
        self.check_process()?;
        let state = self
            .state
            .lock()
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
            .take()
            .ok_or_else(|| PyRuntimeError::new_err("request result already consumed"))?;
        let state = ManuallyDrop::into_inner(state);
        let _context = crate::trace::enter(state.context);
        let _wait = crate::trace::Span::new("ffi.request_wait", 0);
        let (result, mut profile) = detach_request(py, move || {
            // Start now: time between submit and wait belongs to the pipeline,
            // not to a falsely inflated single-RPC stage.
            let mut profile = crate::routing::RequestProfile::new(profiling);
            let result = state.pending.wait(&mut profile);
            drop(state._client);
            result.map(|packet| (packet, profile))
        })
        .map_err(PyRuntimeError::new_err)?;
        let frames = response_frames(py, result);
        profile.record("ffi_output");
        Ok((frames, profile.stages))
    }
}

#[pymethods]
impl RequestTicket {
    fn result(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        self.result_impl(py, false).map(|(frames, _)| frames)
    }

    fn result_profiled(&self, py: Python<'_>) -> PyResult<ProfiledResponse> {
        self.result_impl(py, true)
    }

    fn cancel(&self) -> PyResult<bool> {
        self.check_process()?;
        // Submission may already have changed storage. Drain, never replay or
        // imply that ignoring the result rolls back an accepted write.
        Ok(false)
    }
}

impl Drop for RequestTicket {
    fn drop(&mut self) {
        if self.pid != std::process::id() {
            return; // The parent's worker/channel state is invalid in this child.
        }
        if let Some(state) = self
            .state
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            // Releasing the GIL is essential for in-process parser callbacks.
            // If Python is finalizing, retain the guarded state for process
            // teardown instead of joining a worker that can no longer attach.
            let _ = Python::try_attach(move |py| {
                py.detach(move || drop(ManuallyDrop::into_inner(state)));
            });
        }
    }
}

impl Client {
    fn put_batch_impl(
        &self,
        py: Python<'_>,
        metadata: &[u8],
        sources: Vec<Py<PyAny>>,
        budget: &ChunkBudget,
        chunk_bytes: usize,
        profiling: bool,
    ) -> PyResult<(PutResult, Vec<(&'static str, f64)>)> {
        self.inner
            .check_process()
            .map_err(PyRuntimeError::new_err)?;
        budget.inner.check_open().map_err(PyRuntimeError::new_err)?;
        let _batch = crate::trace::Span::new("ffi.put_batch", 0);
        let mut profile = crate::routing::RequestProfile::new(profiling);
        let spec: crate::batch_put::PutSpec = rmp_serde::from_slice(metadata)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        let callback = match spec.callback {
            Some(rmpv::Value::Binary(bytes)) => Some(bytes),
            None => None,
            _ => return Err(PyValueError::new_err("callback must be serialized bytes")),
        };
        profile.record("ffi_input");
        let plan = detach_request(py, || {
            crate::batch_put::PutPlan::new(
                spec.keys,
                spec.partition,
                spec.columns,
                spec.tags,
                callback,
                chunk_bytes,
            )
        })
        .map_err(|error| match error {
            crate::batch_put::PlanError::Argument(message) => PyValueError::new_err(message),
            crate::batch_put::PlanError::Layout(message) => PyRuntimeError::new_err(message),
        })?;
        if sources.len() != plan.lengths.len() {
            return Err(PyValueError::new_err("put column count mismatch"));
        }
        let sources = {
            // Validate every source before the first submission. Do not retain
            // an ndarray guard or borrowed byte slice across any detach below.
            let frames = sources
                .iter()
                .map(|source| source.bind(py).extract::<PutSource<'_>>())
                .collect::<PyResult<Vec<_>>>()?;
            for (index, (frame, length)) in frames.iter().zip(&plan.lengths).enumerate() {
                if frame.len()? != *length {
                    return Err(PyValueError::new_err("put column byte length mismatch"));
                }
                if let PutSource::Strings(column) = frame
                    && !plan.matches_source_rows(index, column.lengths().iter().copied())
                {
                    return Err(PyValueError::new_err("put string row lengths mismatch"));
                }
                if let PutSource::Rows(array) = frame {
                    let (count, width) = array.as_array().dim();
                    if !plan.matches_source_rows(index, std::iter::repeat_n(width, count)) {
                        return Err(PyValueError::new_err("put tensor row lengths mismatch"));
                    }
                }
                if let PutSource::Segments(rows) = frame
                    && !plan.matches_source_rows(index, rows.iter().map(|row| row.as_array().len()))
                {
                    return Err(PyValueError::new_err("put tensor row lengths mismatch"));
                }
            }
            sources
                .into_iter()
                .zip(frames)
                .map(|(source, frame)| match frame {
                    PutSource::Segments(rows) => PutInput::Segments(
                        rows.iter().map(|row| Bound::clone(row).unbind()).collect(),
                    ),
                    _ => PutInput::Column(source),
                })
                .collect::<Vec<_>>()
        };
        profile.record("batch_prepare");
        let lengths = plan.lengths.clone();
        let mut run = crate::batch_put::PutRun::new(
            Arc::clone(&self.inner),
            plan,
            Arc::clone(&budget.inner),
            profile,
        );
        let result = (|| -> PyResult<_> {
            let mut next = detach_request(py, || run.advance()).map_err(PyRuntimeError::new_err)?;
            while let Some(work) = next {
                let _context = crate::trace::enter(work.context);
                let submit = crate::trace::Span::new("ffi.request_submit", 0);
                let prepared = {
                    let encoding = crate::trace::Span::new(
                        "batch_put.source_plan",
                        work.ranges.iter().map(|r| r.len() as u64).sum(),
                    );
                    let frames = sources
                        .iter()
                        .map(|source| match source {
                            PutInput::Column(source) => source.bind(py).extract::<PutSource<'_>>(),
                            PutInput::Segments(rows) => rows
                                .get(work.rows.clone())
                                .ok_or_else(|| {
                                    PyValueError::new_err("put input changed row count")
                                })?
                                .iter()
                                .map(|row| row.bind(py).try_readonly().map_err(PyErr::from))
                                .collect::<PyResult<Vec<_>>>()
                                .map(PutSource::Segments),
                        })
                        .collect::<PyResult<Vec<_>>>()?;
                    for (frame, length) in frames.iter().zip(&lengths) {
                        // Selected segments are checked against each row below.
                        if !matches!(frame, PutSource::Segments(_)) && frame.len()? != *length {
                            return Err(PyValueError::new_err("put input changed byte length"));
                        }
                    }
                    // Only admitted rows acquire segment guards and UTF-8 views.
                    // Mutable arrays stay under the GIL through the protected
                    // snapshot; no borrow survives advance/submit.
                    let string_bytes: usize = frames
                        .iter()
                        .zip(&work.ranges)
                        .filter(|(frame, _)| matches!(frame, PutSource::Strings(_)))
                        .map(|(_, range)| range.len())
                        .sum();
                    let planning = (string_bytes != 0).then(|| {
                        crate::trace::Span::new("strings.snapshot.plan", string_bytes as u64)
                    });
                    let encoded = frames
                        .iter()
                        .map(|frame| match frame {
                            PutSource::Strings(column) => {
                                column.rows(py, work.rows.clone()).map(Some)
                            }
                            _ => Ok(None),
                        })
                        .collect::<PyResult<Vec<_>>>()?;
                    let plans = frames
                        .iter()
                        .zip(&encoded)
                        .zip(&work.ranges)
                        .zip(&work.request.fields)
                        .map(|(((frame, encoded), range), field)| {
                            let pieces = match (frame, encoded) {
                                (_, Some(rows)) => rows
                                    .iter()
                                    .flat_map(|((header, count), bytes)| {
                                        [&header[..*count], *bytes]
                                    })
                                    .collect(),
                                (PutSource::Frame(frame), None) => {
                                    vec![frame.bytes()?.get(range.clone()).ok_or_else(|| {
                                        PyValueError::new_err("put input changed byte length")
                                    })?]
                                }
                                (PutSource::Rows(array), None) => {
                                    let rows = array.as_array();
                                    if work.rows.end > rows.nrows()
                                        || work.rows.len().checked_mul(rows.ncols())
                                            != Some(range.len())
                                    {
                                        return Err(PyValueError::new_err(
                                            "put input changed row layout",
                                        ));
                                    }
                                    let selected = rows.slice_move(s![work.rows.clone(), ..]);
                                    match selected.to_slice() {
                                        Some(bytes) => vec![bytes],
                                        None => selected
                                            .into_outer_iter()
                                            .map(|row| {
                                                row.to_slice().ok_or_else(|| {
                                                    PyValueError::new_err(
                                                        "put source rows must be contiguous",
                                                    )
                                                })
                                            })
                                            .collect::<PyResult<Vec<_>>>()?,
                                    }
                                }
                                (PutSource::Segments(rows), None) => rows
                                    .iter()
                                    .zip(field.sizes.iter())
                                    .map(|(row, size)| {
                                        let bytes = row.as_slice().map_err(|error| {
                                            PyValueError::new_err(error.to_string())
                                        })?;
                                        if bytes.len() != *size {
                                            return Err(PyValueError::new_err(
                                                "put input changed row layout",
                                            ));
                                        }
                                        Ok(bytes)
                                    })
                                    .collect::<PyResult<Vec<_>>>()?,
                                _ => unreachable!(),
                            };
                            crate::copy_executor::CopyPlan::new(pieces)
                                .map_err(PyValueError::new_err)
                        })
                        .collect::<PyResult<Vec<_>>>()?;
                    if let Some(planning) = planning {
                        planning.finish(0);
                    }
                    encoding.finish(0);
                    run.snapshot_sources(&work, &plans)
                        .map_err(PyRuntimeError::new_err)?
                };
                // No Python input is borrowed between submitting this snapshot
                // and admitting the next chunk, so retain the detached scope.
                next = detach_request(py, || {
                    let result = run.submit(work, prepared);
                    submit.finish(i32::from(result.is_err()));
                    result?;
                    run.advance()
                })
                .map_err(PyRuntimeError::new_err)?;
            }
            run.finish().map_err(PyRuntimeError::new_err)
        })();
        run.profile.record("batch_complete");
        let mut profile =
            std::mem::replace(&mut run.profile, crate::routing::RequestProfile::new(false));
        // Snapshot/encoding errors can leave earlier requests in flight. Their
        // drain may require a Python parser; never drop the run under the GIL.
        py.detach(move || drop(run));
        let (tags, names) = result?;
        let tags =
            rmp_serde::to_vec(&tags).map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
        let result = (PyBytes::new(py, &tags).unbind(), names);
        profile.record("ffi_output");
        Ok((result, profile.stages))
    }

    /// All source forms share routing validation and the owned send layout.
    /// Keep the GIL through snapshot: a mixed request can contain mutable array
    /// aliases even though its string owners are immutable. No source borrow or
    /// partial encoded output survives into admission/network waits.
    fn snapshot_frames(
        &self,
        py: Python<'_>,
        frames: &[InputFrame<'_>],
        profile: &mut crate::routing::RequestProfile,
    ) -> PyResult<crate::routing::PreparedRequest> {
        if !frames
            .iter()
            .any(|frame| matches!(frame, InputFrame::Strings(_)))
        {
            let packet = frames
                .iter()
                .map(InputFrame::bytes)
                .collect::<PyResult<Vec<_>>>()?;
            return self
                .inner
                .snapshot(&packet, profile)
                .map_err(PyRuntimeError::new_err);
        }
        let (header, frames) = frames
            .split_first()
            .ok_or_else(|| PyValueError::new_err("invalid frame count"))?;
        let header = header.bytes()?;
        let mut planning = crate::trace::Span::new("strings.snapshot.plan", 0);
        // Match the eager encoder's aggregate chunk limit before creating any
        // output. Deferral removes a copy, never the existing admission bound.
        let total = frames
            .iter()
            .try_fold(0usize, |sum, frame| {
                sum.checked_add(match frame {
                    InputFrame::Strings(chunk) => chunk.length,
                    _ => 0,
                })
            })
            .filter(|&total| total <= crate::protocol::MAX_BYTES / 2)
            .ok_or_else(|| PyValueError::new_err("string column chunk exceeds payload limit"))?;
        planning.set_bytes(total as u64);
        let encoded = frames
            .iter()
            .map(|frame| match frame {
                InputFrame::Strings(chunk) => chunk.rows(py).map(Some),
                _ => Ok(None),
            })
            .collect::<PyResult<Vec<_>>>()?;
        let plans = frames
            .iter()
            .zip(&encoded)
            .map(|(frame, encoded)| {
                let pieces = match encoded {
                    Some(rows) => rows
                        .iter()
                        .flat_map(|((header, count), bytes)| [&header[..*count], *bytes])
                        .collect(),
                    None => vec![frame.bytes()?],
                };
                crate::copy_executor::CopyPlan::new(pieces).map_err(PyValueError::new_err)
            })
            .collect::<PyResult<Vec<_>>>()?;
        planning.finish(0);
        self.inner
            .snapshot_sources(header, &plans, profile)
            .map_err(PyRuntimeError::new_err)
    }

    fn submit_impl(
        &self,
        py: Python<'_>,
        frames: Vec<InputFrame<'_>>,
        profiling: bool,
    ) -> PyResult<(RequestTicket, Vec<(&'static str, f64)>)> {
        self.inner
            .check_process()
            .map_err(PyRuntimeError::new_err)?;
        let context = frames
            .first()
            .map(InputFrame::bytes)
            .transpose()?
            .and_then(crate::trace::packet_context)
            .unwrap_or_else(crate::trace::context);
        let _context = crate::trace::enter(context);
        let _submit = crate::trace::Span::new("ffi.request_submit", 0);
        let mut profile = crate::routing::RequestProfile::new(profiling);
        profile.record("ffi_input");
        let prepared = self.snapshot_frames(py, &frames, &mut profile)?;
        drop(frames);
        let pending = detach_request(py, || self.inner.submit_prepared(prepared, &mut profile))
            .map_err(PyRuntimeError::new_err)?;
        Ok((
            RequestTicket {
                pid: std::process::id(),
                state: Mutex::new(Some(ManuallyDrop::new(SubmittedRequest {
                    pending,
                    _client: Arc::clone(&self.inner),
                    context,
                }))),
            },
            profile.stages,
        ))
    }

    fn request_impl(
        &self,
        py: Python<'_>,
        frames: Vec<InputFrame<'_>>,
        profiling: bool,
    ) -> PyResult<ProfiledResponse> {
        self.inner
            .check_process()
            .map_err(PyRuntimeError::new_err)?;
        let mut profile = crate::routing::RequestProfile::new(profiling);
        let snapshot = frames
            .iter()
            .any(|frame| !matches!(frame, InputFrame::Bytes(_)));
        let _context = frames
            .first()
            .map(InputFrame::bytes)
            .transpose()?
            .and_then(crate::trace::packet_context)
            .map(crate::trace::enter);
        let _ffi = crate::trace::Span::new("ffi.request", 0);
        profile.record("ffi_input");
        let result = if snapshot {
            let prepared = self.snapshot_frames(py, &frames, &mut profile)?;
            // End every mutable-array borrow before releasing the GIL. Only
            // independently owned packets survive into connection waits/RPC.
            drop(frames);
            detach_request(py, || self.inner.call_prepared(prepared, &mut profile))
        } else {
            // The original immutable-bytes path can overlap split and RPC.
            // Keep its Python owners alive until all submitted calls have drained.
            let packet = frames
                .iter()
                .map(InputFrame::bytes)
                .collect::<PyResult<Vec<_>>>()?;
            detach_request(py, || self.inner.call(&packet, &mut profile))
        }
        .map_err(PyRuntimeError::new_err)?;
        let frames = response_frames(py, result);
        profile.record("ffi_output");
        Ok((frames, profile.stages))
    }
}

#[pymethods]
impl Client {
    #[new]
    #[pyo3(signature = (backend, endpoints, concurrency=8, timeout=5.0, copy_concurrency=None, queue_capacity=None, cache_bytes=crate::protocol::MAX_BYTES))]
    fn new(
        backend: String,
        endpoints: Vec<String>,
        concurrency: usize,
        timeout: f64,
        copy_concurrency: Option<usize>,
        queue_capacity: Option<usize>,
        cache_bytes: usize,
    ) -> PyResult<Self> {
        if !timeout.is_finite() || timeout <= 0.0 || timeout > 3600.0 {
            return Err(PyValueError::new_err(
                "timeout must be in (0, 3600] seconds",
            ));
        }
        Ok(Self {
            inner: Arc::new(
                crate::routing::Client::new(
                    backend,
                    endpoints,
                    concurrency,
                    Duration::from_secs_f64(timeout),
                    copy_concurrency.unwrap_or_else(|| available_parallelism().min(64)),
                    queue_capacity.unwrap_or(concurrency),
                    cache_bytes,
                )
                .map_err(PyValueError::new_err)?,
            ),
        })
    }
    fn request(&self, py: Python<'_>, frames: Vec<InputFrame<'_>>) -> PyResult<Vec<Py<PyAny>>> {
        self.request_impl(py, frames, false)
            .map(|(frames, _)| frames)
    }

    fn encode_strings<'py>(
        &self,
        py: Python<'py>,
        columns: Vec<PyRef<'py, crate::object_column::StringColumn>>,
        start: usize,
        stop: usize,
    ) -> PyResult<Vec<Bound<'py, PyArray1<u8>>>> {
        self.inner
            .check_process()
            .map_err(PyRuntimeError::new_err)?;
        crate::object_column::encode_columns(py, columns, start, stop, self.inner.copy_executor())
    }

    fn decode_strings<'py>(
        &self,
        py: Python<'py>,
        input: PyReadonlyArray1<'py, u8>,
        sizes: Vec<usize>,
    ) -> PyResult<Option<Bound<'py, pyo3::types::PyList>>> {
        self.inner
            .check_process()
            .map_err(PyRuntimeError::new_err)?;
        crate::object_column::decode_column(py, input, sizes, Some(self.inner.copy_executor()))
    }

    fn submit(&self, py: Python<'_>, frames: Vec<InputFrame<'_>>) -> PyResult<RequestTicket> {
        self.submit_impl(py, frames, false)
            .map(|(ticket, _)| ticket)
    }

    fn submit_profiled(
        &self,
        py: Python<'_>,
        frames: Vec<InputFrame<'_>>,
    ) -> PyResult<(RequestTicket, Vec<(&'static str, f64)>)> {
        self.submit_impl(py, frames, true)
    }

    fn put_batch(
        &self,
        py: Python<'_>,
        metadata: &[u8],
        sources: Vec<Py<PyAny>>,
        budget: &ChunkBudget,
        chunk_bytes: usize,
    ) -> PyResult<PutResult> {
        self.put_batch_impl(py, metadata, sources, budget, chunk_bytes, false)
            .map(|(result, _)| result)
    }

    fn put_batch_profiled(
        &self,
        py: Python<'_>,
        metadata: &[u8],
        sources: Vec<Py<PyAny>>,
        budget: &ChunkBudget,
        chunk_bytes: usize,
    ) -> PyResult<(PutResult, Vec<(&'static str, f64)>)> {
        self.put_batch_impl(py, metadata, sources, budget, chunk_bytes, true)
    }

    fn prepare_connections(&self, py: Python<'_>) -> PyResult<usize> {
        detach_request(py, || self.inner.prepare_connections()).map_err(PyRuntimeError::new_err)
    }

    #[getter]
    fn direct_rma(&self) -> bool {
        self.inner.direct_rma
    }

    fn prepare_get(
        &self,
        py: Python<'_>,
        keys: Vec<String>,
        partition: String,
        select_fields: Option<Vec<String>>,
        chunk_bytes: usize,
    ) -> PyResult<ReadBatch> {
        let inner = detach_request(py, || {
            crate::batch_read::ReadBatch::prepare(
                &self.inner,
                keys,
                partition,
                select_fields,
                chunk_bytes,
            )
        })
        .map_err(read_error)?;
        Ok(ReadBatch {
            client: Arc::clone(&self.inner),
            inner,
        })
    }
    fn request_profiled(
        &self,
        py: Python<'_>,
        frames: Vec<InputFrame<'_>>,
    ) -> PyResult<ProfiledResponse> {
        self.request_impl(py, frames, true)
    }
    fn get_into(
        &self,
        py: Python<'_>,
        header: &[u8],
        output: &BatchOutput,
        index: usize,
    ) -> PyResult<()> {
        let _context = crate::trace::packet_context(header).map(crate::trace::enter);
        let _ffi = crate::trace::Span::new("ffi.get_into", 0);
        detach_request(py, || self.inner.get_into(header, &output.inner, index)).map_err(
            |e| match e {
                crate::output::ReadError::Invalid(error) => PyRuntimeError::new_err(error),
                crate::output::ReadError::Response(error) => PyValueError::new_err(error),
            },
        )
    }
    fn close(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| {
            self.inner.close();
            crate::trace::flush().map(|_| ())
        })
        .map_err(PyRuntimeError::new_err)
    }
    fn placements(&self, keys: Vec<String>) -> Vec<usize> {
        self.inner.placements(&keys)
    }
}

#[pyclass(frozen)]
struct ReadBatch {
    client: Arc<crate::routing::Client>,
    inner: crate::batch_read::ReadBatch,
}

#[pymethods]
impl ReadBatch {
    #[staticmethod]
    fn from_batches(
        py: Python<'_>,
        batches: Vec<PyRef<'_, ReadBatch>>,
        positions: Vec<Vec<usize>>,
    ) -> PyResult<Self> {
        let client = &batches
            .first()
            .ok_or_else(|| PyValueError::new_err("empty read batches"))?
            .client;
        if batches
            .iter()
            .any(|batch| !Arc::ptr_eq(client, &batch.client))
        {
            return Err(PyValueError::new_err(
                "merged reads require one native client",
            ));
        }
        let references: Vec<_> = batches.iter().map(|batch| &batch.inner).collect();
        let inner = py
            .detach(|| crate::batch_read::ReadBatch::merge(&references, &positions, client))
            .map_err(PyValueError::new_err)?;
        Ok(Self {
            inner,
            client: Arc::clone(client),
        })
    }

    fn execute_into(
        &self,
        py: Python<'_>,
        output: &BatchOutput,
        index: usize,
        budget: Option<&ChunkBudget>,
    ) -> PyResult<()> {
        detach_request(py, || {
            let transfer = self.inner.execute_into(
                &output.inner,
                index,
                &self.client,
                budget.map(|budget| &budget.inner),
            );
            let release = self
                .inner
                .release_lease()
                .map_err(crate::output::ReadError::from);
            transfer.and(release)
        })
        .map_err(read_error)
    }

    fn has_column_groups(&self) -> bool {
        self.inner.has_column_groups()
    }

    /// Internal decoder only; user data_parser requests retain their existing
    /// per-shard callback semantics. Decode errors are saved until all network
    /// work drains, preserving network-before-field error precedence.
    fn execute_decoded(
        &self,
        py: Python<'_>,
        budget: &ChunkBudget,
        decoder: Py<PyAny>,
    ) -> PyResult<Vec<Py<PyAny>>> {
        if !self.inner.has_column_groups() {
            return Err(PyRuntimeError::new_err(
                "read batch has no independent column groups",
            ));
        }
        let mut results: Vec<Option<Py<PyAny>>> =
            (0..self.inner.group_count()).map(|_| None).collect();
        let mut decode_error: Option<(usize, PyErr)> = None;
        // This interval alternates detached network work with attached decode;
        // do not label the entire interval ffi.gil_released.
        let _execution = crate::trace::Span::new("batch_read.execute_decode", 0);
        let network = py.detach(|| {
            let transfer = self
                .inner
                .execute_all_with(&self.client, &budget.inner, |index| {
                    let (schema, payload) = self.inner.finish_group(index)?;
                    // A higher-index group may finish first. Keep original
                    // field error precedence even when scheduling prioritizes
                    // expensive materialization. Network errors still win.
                    if decode_error
                        .as_ref()
                        .is_none_or(|(failed, _)| index < *failed)
                    {
                        let attachment = crate::trace::Span::new("batch_read.decode_attach", 0);
                        Python::attach(|py| {
                            attachment.finish(0);
                            let result = (|| -> PyResult<_> {
                                let _decode =
                                    crate::trace::Span::new("batch_read.consume_group", 0);
                                let views = Py::new(
                                    py,
                                    OutputColumns {
                                        columns: payload.into_iter(),
                                    },
                                )?;
                                let result = decoder.call1(py, (PyBytes::new(py, &schema), &views));
                                // An exception traceback may retain the iterator.
                                // Unconsumed columns still belong to this call.
                                views.borrow_mut(py).columns = Vec::new().into_iter();
                                result
                            })();
                            match result {
                                Ok(result) => results[index] = Some(result),
                                Err(error) => decode_error = Some((index, error)),
                            }
                        });
                    }
                    Ok(())
                });
            let release = self
                .inner
                .release_lease()
                .map_err(crate::output::ReadError::from);
            transfer.and(release)
        });
        network.map_err(read_error)?;
        if let Some((_, error)) = decode_error {
            return Err(error);
        }
        results
            .into_iter()
            .map(|result| {
                result.ok_or_else(|| PyRuntimeError::new_err("missing decoded column group"))
            })
            .collect()
    }

    fn execute_all(&self, py: Python<'_>, budget: &ChunkBudget) -> PyResult<()> {
        detach_request(py, || self.inner.execute_all(&self.client, &budget.inner))
            .map_err(read_error)
    }

    fn plans(&self) -> PyResult<Vec<(usize, usize, usize)>> {
        self.inner.plans().map_err(PyRuntimeError::new_err)
    }

    fn execute(&self, py: Python<'_>, index: usize) -> PyResult<()> {
        detach_request(py, || self.inner.execute(&self.client, index)).map_err(read_error)
    }

    fn finish(&self, py: Python<'_>) -> PyResult<(Py<PyBytes>, Vec<Py<PyAny>>)> {
        let (schema, payload) =
            detach_request(py, || self.inner.finish()).map_err(PyRuntimeError::new_err)?;
        let _views = crate::trace::Span::new(
            "ffi.output_views",
            payload.iter().map(|c| c.len() as u64).sum(),
        );
        Ok((
            PyBytes::new(py, &schema).unbind(),
            payload
                .into_iter()
                .map(|c| output_view(py, c))
                .collect::<PyResult<_>>()?,
        ))
    }
}

#[pyclass(frozen)]
struct BatchOutput {
    inner: Arc<crate::output::BatchOutput>,
}

#[pymethods]
impl BatchOutput {
    #[staticmethod]
    fn from_batches(
        py: Python<'_>,
        batches: Vec<PyRef<'_, ReadBatch>>,
        positions: Vec<Vec<usize>>,
    ) -> PyResult<(Self, Py<PyBytes>)> {
        let batches: Vec<_> = batches.iter().map(|b| &b.inner).collect();
        let (inner, schema) = py
            .detach(|| crate::batch_read::ReadBatch::merged_output(&batches, &positions))
            .map_err(PyValueError::new_err)?;
        Ok((Self { inner }, PyBytes::new(py, &schema).unbind()))
    }

    #[new]
    #[pyo3(signature = (keys, schema, ranges, order=None))]
    fn new(
        py: Python<'_>,
        keys: Vec<String>,
        schema: &[u8],
        ranges: Vec<(usize, usize)>,
        order: Option<Vec<usize>>,
    ) -> PyResult<Self> {
        let fields =
            rmp_serde::from_slice(schema).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let inner = py
            .detach(|| match order {
                None => crate::output::BatchOutput::new(keys, fields, ranges),
                Some(order) => {
                    crate::output::BatchOutput::mapped(keys, fields, ranges, Some(order))
                }
            })
            .map_err(PyValueError::new_err)?;
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    fn finish(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        let columns = py
            .detach(|| self.inner.finish())
            .map_err(PyRuntimeError::new_err)?;
        let _views = crate::trace::Span::new(
            "ffi.output_views",
            columns.iter().map(|c| c.len() as u64).sum(),
        );
        columns.into_iter().map(|c| output_view(py, c)).collect()
    }
}

type ReadOrder = (Vec<usize>, Vec<(usize, usize)>);

#[pyfunction]
fn plan_read(
    py: Python<'_>,
    schema: &[u8],
    groups: &[u8],
    rows: usize,
    limit: usize,
) -> PyResult<ReadOrder> {
    let fields: Vec<crate::protocol::Field> =
        rmp_serde::from_slice(schema).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let groups = rmp_serde::from_slice(groups).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let plan = py
        .detach(|| crate::read_plan::plan(&fields, rows, groups, limit))
        .map_err(PyValueError::new_err)?;
    Ok((plan.order, plan.ranges))
}

#[pyfunction]
fn available_parallelism() -> usize {
    // std accounts for CPU affinity and platform/container CPU restrictions.
    std::thread::available_parallelism().map_or(1, usize::from)
}

#[pyclass]
struct Server {
    inner: Mutex<crate::transport::Server>,
    endpoint: String,
}
#[pymethods]
impl Server {
    #[new]
    #[pyo3(signature = (backend, endpoint, workers=8, cache_bytes=crate::protocol::MAX_BYTES))]
    fn new(
        py: Python<'_>,
        backend: String,
        endpoint: String,
        workers: usize,
        cache_bytes: usize,
    ) -> PyResult<Self> {
        let server = py
            .detach(|| crate::transport::Server::start(&backend, &endpoint, workers, cache_bytes))
            .map_err(PyRuntimeError::new_err)?;
        Ok(Self {
            endpoint: server.endpoint.clone(),
            inner: Mutex::new(server),
        })
    }
    #[getter]
    fn endpoint(&self) -> &str {
        &self.endpoint
    }
    fn close(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| {
            self.inner.lock().map_err(|e| e.to_string())?.close()?;
            crate::trace::flush().map(|_| ())
        })
        .map_err(PyRuntimeError::new_err)
    }
}

#[pyfunction]
fn available_backends() -> Vec<&'static str> {
    if cfg!(feature = "ucx") {
        vec!["zmq", "ucx"]
    } else {
        vec!["zmq"]
    }
}

#[pyclass(unsendable)]
struct TraceScope {
    span: Option<crate::trace::Span>,
    context: Option<crate::trace::Guard>,
    flush: bool,
}

#[pymethods]
impl TraceScope {
    fn __enter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }
    fn set_bytes(&mut self, bytes: u64) {
        if let Some(span) = &mut self.span {
            span.set_bytes(bytes);
        }
    }
    fn __exit__(
        &mut self,
        py: Python<'_>,
        exception: &Bound<'_, PyAny>,
        _value: &Bound<'_, PyAny>,
        _tb: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let failed = !exception.is_none();
        if let Some(span) = self.span.take() {
            span.finish(i32::from(failed));
        }
        let flush_result = if self.flush {
            // Keep the operation context until the diagnostic wait is recorded.
            // This interval is outside the inner API span but still inside its
            // Python caller; it includes GIL reacquisition after native flush.
            let waiting = crate::trace::Span::new("trace.flush_wait", 0);
            let result = py.detach(crate::trace::flush);
            waiting.finish(i32::from(result.is_err()));
            Some(result)
        } else {
            None
        };
        self.context.take();
        if !failed && let Some(result) = flush_result {
            result.map_err(PyRuntimeError::new_err)?;
        }
        Ok(())
    }
}

#[pyfunction]
fn trace_enabled() -> PyResult<bool> {
    crate::trace::configured().map_err(PyRuntimeError::new_err)?;
    Ok(crate::trace::enabled())
}

#[pyfunction]
fn trace_set_recording(py: Python<'_>, active: bool) -> PyResult<()> {
    py.detach(|| crate::trace::set_recording(active))
        .map_err(PyRuntimeError::new_err)
}

#[pyfunction]
#[pyo3(signature=(name, bytes=0, api=false, context=None))]
fn trace_scope(
    name: &str,
    bytes: u64,
    api: bool,
    context: Option<[u64; 8]>,
) -> PyResult<TraceScope> {
    let name = match name {
        "driver.put" => "driver.put",
        "driver.get" => "driver.get",
        "actor.put" => "actor.put",
        "actor.get" => "actor.get",
        "api.put" => "api.put",
        "api.get" => "api.get",
        "python.prepare" => "python.prepare",
        "python.encode" => "python.encode",
        "python.call" => "python.call",
        "python.submit_put" => "python.submit_put",
        "python.await_chunk" => "python.await_chunk",
        "python.layout" => "python.layout",
        "python.read_plan" => "python.read_plan",
        "python.output_alloc" => "python.output_alloc",
        "python.decode" => "python.decode",
        "python.prepare.nested_metadata" => "python.prepare.nested_metadata",
        "python.prepare.object_list" => "python.prepare.object_list",
        "python.prepare.object_pack" => "python.prepare.object_pack",
        "python.encode.variable_join" => "python.encode.variable_join",
        "python.encode.object_pack" => "python.encode.object_pack",
        "python.decode.object_unpack" => "python.decode.object_unpack",
        "python.decode.tensor_rows" => "python.decode.tensor_rows",
        "python.decode.nested_assemble" => "python.decode.nested_assemble",
        "python.decode.object_assemble" => "python.decode.object_assemble",
        "python.gc.generation0" => "python.gc.generation0",
        "python.gc.generation1" => "python.gc.generation1",
        "python.gc.generation2" => "python.gc.generation2",
        "python.output_copy" => "python.output_copy",
        "python.chunk" => "python.chunk",
        "python.consume_chunk" => "python.consume_chunk",
        _ => return Err(PyValueError::new_err("unknown diagnostic stage")),
    };
    crate::trace::configured().map_err(PyRuntimeError::new_err)?;
    let enabled = crate::trace::enabled();
    let context = if enabled {
        context
            .map(|value| crate::trace::enter(crate::trace::Context(value)))
            .or_else(|| {
                (api && crate::trace::context().0[2] == 0)
                    .then(|| crate::trace::enter(crate::trace::api_context()))
            })
    } else {
        None
    };
    Ok(TraceScope {
        span: enabled.then(|| crate::trace::Span::new(name, bytes)),
        context,
        flush: enabled && api,
    })
}

#[pyfunction]
#[pyo3(signature=(chunk=None))]
fn trace_context(chunk: Option<u64>) -> Option<[u64; 8]> {
    if !crate::trace::enabled() {
        return None;
    }
    if let Some(chunk) = chunk {
        crate::trace::chunk(chunk);
    }
    let mut value = crate::trace::namespaced_context();
    value.0[4] = crate::trace::id();
    Some(value.0)
}

#[pyfunction]
fn trace_flush(py: Python<'_>) -> PyResult<String> {
    py.detach(crate::trace::flush)
        .map_err(PyRuntimeError::new_err)
}

#[cfg(feature = "ucx")]
#[pyfunction]
#[pyo3(signature = (endpoint, receiving, frame_bytes, depth, iterations, timeout_seconds, receive_segments=1, range_messages=false))]
#[allow(clippy::too_many_arguments)] // Preserve named parameters of the diagnostic Python entrypoint.
fn _ucx_registered_probe(
    py: Python<'_>,
    endpoint: String,
    receiving: bool,
    frame_bytes: usize,
    depth: usize,
    iterations: usize,
    timeout_seconds: f64,
    receive_segments: usize,
    range_messages: bool,
) -> PyResult<String> {
    py.detach(|| {
        crate::transport::ucx_registered_probe(
            &endpoint,
            receiving,
            frame_bytes,
            depth,
            iterations,
            timeout_seconds,
            crate::transport::RegisteredReceive {
                segments: receive_segments,
                range_messages,
            },
        )
    })
    .map(|result| result.to_string())
    .map_err(PyRuntimeError::new_err)
}

#[cfg(feature = "ucx")]
#[pyfunction]
#[allow(clippy::too_many_arguments)] // Explicit parameters for an internal diagnostic.
fn _ucx_registered_group_probe(
    py: Python<'_>,
    endpoint: String,
    receiving: bool,
    frame_bytes: usize,
    depth: usize,
    iterations: usize,
    timeout_seconds: f64,
    receive_segments: usize,
    range_messages: bool,
    owners: usize,
) -> PyResult<String> {
    py.detach(|| {
        crate::transport::ucx_registered_group_probe(
            &endpoint,
            receiving,
            frame_bytes,
            depth,
            iterations,
            timeout_seconds,
            crate::transport::RegisteredReceive {
                segments: receive_segments,
                range_messages,
            },
            owners,
        )
    })
    .map(|result| result.to_string())
    .map_err(PyRuntimeError::new_err)
}

#[cfg(feature = "ucx")]
#[pyfunction]
fn _ucx_stream_probe(
    py: Python<'_>,
    endpoint: String,
    receiving: bool,
    configuration: String,
) -> PyResult<String> {
    py.detach(|| crate::transport::ucx_stream_probe(&endpoint, receiving, &configuration))
        .map(|result| result.to_string())
        .map_err(PyRuntimeError::new_err)
}

#[pymodule]
fn _rust(module: &Bound<'_, PyModule>) -> PyResult<()> {
    crate::catalog::register(module)?;
    module.add_class::<crate::object_column::StringColumn>()?;
    module.add_class::<crate::object_column::StringChunk>()?;
    module.add_function(wrap_pyfunction!(
        crate::object_column::decode_strings,
        module
    )?)?;
    module.add_class::<ChunkBudget>()?;
    module.add_class::<ChunkPermit>()?;
    module.add_class::<Client>()?;
    module.add_class::<RequestTicket>()?;
    module.add_class::<BatchOutput>()?;
    module.add_class::<ReadBatch>()?;
    module.add_function(wrap_pyfunction!(plan_read, module)?)?;
    module.add_class::<TraceScope>()?;
    module.add_function(wrap_pyfunction!(trace_enabled, module)?)?;
    module.add_function(wrap_pyfunction!(trace_set_recording, module)?)?;
    module.add_function(wrap_pyfunction!(trace_scope, module)?)?;
    module.add_function(wrap_pyfunction!(available_parallelism, module)?)?;
    module.add_function(wrap_pyfunction!(trace_context, module)?)?;
    module.add_function(wrap_pyfunction!(trace_flush, module)?)?;
    #[cfg(feature = "ucx")]
    module.add_function(wrap_pyfunction!(_ucx_registered_probe, module)?)?;
    #[cfg(feature = "ucx")]
    module.add_function(wrap_pyfunction!(_ucx_registered_group_probe, module)?)?;
    #[cfg(feature = "ucx")]
    module.add_function(wrap_pyfunction!(_ucx_stream_probe, module)?)?;
    module.add_class::<Server>()?;
    module.add_function(wrap_pyfunction!(available_backends, module)?)?;
    Ok(())
}
