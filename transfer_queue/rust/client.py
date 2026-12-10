# SPDX-License-Identifier: Apache-2.0
"""Tensor conversion at the Python boundary; routing, transport and state live in Rust."""

from copy import copy
from math import prod
from time import perf_counter
from typing import NamedTuple

import cloudpickle
import msgpack
import numpy as np
import torch
from tensordict import NonTensorData, NonTensorStack, TensorDict

from transfer_queue import _rust
from transfer_queue.utils.tensor_utils import _pack_tensor_values

from . import tracing
from .pipeline import ChunkBudget, run_chunks, run_submissions


def _request_frames(op, partition, keys, payload, metadata):
    header = dict(version=1, op=op, partition=partition, keys=list(keys), **metadata)
    trace = _rust.trace_context(None)
    if trace is not None:
        header["trace"] = trace
    return [msgpack.packb(header, use_bin_type=True), *payload]


def _response(frames, op, parser):
    response = msgpack.unpackb(frames[0], raw=False)
    if response["error"] is not None:
        if op in ("put", "update", "describe") or parser:
            raise RuntimeError(response["error"])
        raise ValueError(response["error"])
    return response, frames[1:]


class _PendingPut:
    def __init__(self, native):
        self.native = native

    def result(self):
        return _response(self.native.result(), "put", False)[0]

    def cancel(self):
        return self.native.cancel()


class _TracedTicket:
    def __init__(self, ticket, context):
        self.ticket, self.context = ticket, context

    def result(self):
        with _rust.trace_scope("python.await_chunk", context=self.context):
            return self.context, self.ticket.result()

    def cancel(self):
        return self.ticket.cancel()


def _keys(keys):
    keys = [keys] if isinstance(keys, str) else list(keys)
    if not keys or any(not isinstance(key, str) or not key for key in keys):
        raise ValueError("keys must be nonempty strings")
    return keys


def _names(fields):
    return [fields] if isinstance(fields, str) else fields


def _plain(value):
    if type(value) in (type(None), bool, int, float, str, bytes):
        return value
    if type(value) is list:
        return [_plain(v) for v in value]
    if type(value) is dict and all(type(k) is str for k in value):
        return {k: _plain(v) for k, v in value.items()}
    return msgpack.ExtType(42, cloudpickle.dumps(value))


def _unpack_object(value):
    return msgpack.unpackb(
        value,
        raw=False,
        ext_hook=lambda code, data: cloudpickle.loads(data) if code == 42 else msgpack.ExtType(code, data),
    )


def _tensor_bytes(tensor):
    if tensor.device.type != "cpu":
        raise NotImplementedError("prototype accepts host tensors only")
    return tensor.detach().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


def _tensor_view(tensor):
    if tensor.device.type != "cpu":
        raise NotImplementedError("prototype accepts host tensors only")
    return tensor.detach().contiguous().reshape(-1).view(torch.uint8).numpy()


def _tensor_rows(tensor):
    # Hash routing leaves gaps between dense rows. Preserve those gaps until
    # the native chunk has admission, then snapshot only its selected rows.
    count = tensor.shape[0]
    width = tensor.numel() // count
    return tensor.detach().as_strided((count, width), (tensor.stride(0), 1)).view(torch.uint8).numpy()


def _tensor_row_views(rows):
    # Routed jagged rows often share storage. One retained byte view avoids
    # repeated Tensor conversions while slices still expose only selected rows.
    storages, values = {}, []
    for row in rows:
        storage = row.untyped_storage()
        if storage not in storages:
            storages[storage] = (
                row.detach().reshape(-1).view(torch.uint8).as_strided((storage.nbytes(),), (1,), 0).numpy()
            )
        start = row.storage_offset() * row.element_size()
        values.append(storages[storage][start : start + row.numel() * row.element_size()])
    return values


class _DenseColumn(NamedTuple):
    values: np.ndarray
    row_bytes: int


class _VariableColumn(NamedTuple):
    values: np.ndarray
    offsets: list[int]


class _RowColumn(NamedTuple):
    values: list[np.ndarray]


def _packed_jagged(column, count):
    """Borrow a packed first-ragged-dimension column; snapshots still own sends."""
    if column.layout != torch.jagged or not column.is_contiguous() or column.lengths() is not None:
        return None
    # A jagged dimension elsewhere needs a different byte layout. Its public
    # symbolic shape identifies it without relying on Tensor internals.
    if column.dim() < 2 or not isinstance(column.shape[1], torch.SymInt):
        return None
    values = column.values()
    if not values.is_contiguous():
        return None
    offsets = column.offsets().tolist()
    if (
        len(offsets) != count + 1
        or offsets[0] != 0
        or offsets[-1] != values.shape[0]
        or any(a > b for a, b in zip(offsets, offsets[1:], strict=False))
    ):
        return None
    tail = list(values.shape[1:])
    stride = prod(tail) * values.element_size()
    lengths = [b - a for a, b in zip(offsets, offsets[1:], strict=False)]
    layout = dict(format="jagged", lengths=lengths, tail=tail, sizes=[length * stride for length in lengths])
    return layout, _VariableColumn(_tensor_view(values), [offset * stride for offset in offsets])


@tracing.timed("python.prepare")
def _prepare(fields, count, *, compact=False, compact_jagged=False):
    if fields is None:
        return [], []
    if not isinstance(fields, (TensorDict, dict)) or (
        isinstance(fields, TensorDict) and list(fields.batch_size) != [count]
    ):
        raise ValueError("fields must be a TensorDict with batch_size == len(keys)")
    schema, columns = [], []
    for name, column in fields.items():
        if not isinstance(name, str) or not name:
            raise ValueError("field names must be nonempty strings")
        if isinstance(fields, dict) and len(column) != count:
            raise ValueError("column row count must match keys")
        if (
            isinstance(column, list)
            and column
            and all(
                isinstance(row, torch.Tensor)
                and not row.is_nested
                and row.device.type == "cpu"
                and row.dtype == column[0].dtype
                and row.dim() == column[0].dim()
                and row.is_contiguous()
                for row in column
            )
        ):
            schema.append(
                dict(
                    name=name,
                    kind="tensor",
                    dtype=str(column[0].dtype).removeprefix("torch."),
                    shapes=[list(row.shape) for row in column],
                    sizes=[row.numel() * row.element_size() for row in column],
                )
            )
            columns.append(_RowColumn(_tensor_row_views(column)))
            continue
        if isinstance(fields, dict) and not isinstance(column, (torch.Tensor, NonTensorStack)):
            # Routed object rows already have their final order. Wrapping them
            # only to unwrap them for encoding adds per-row Python objects.
            column = (
                _pack_tensor_values(column) if all(isinstance(row, torch.Tensor) for row in column) else list(column)
            )
        if isinstance(column, torch.Tensor):
            if column.device.type != "cpu":
                raise NotImplementedError("prototype accepts host tensors only")
            kind = "tensor"
            dtype = str(column.dtype).removeprefix("torch.")
            if not column.is_nested:
                row_bytes = column.numel() * column.element_size() // count
                if compact:
                    schema.append(
                        dict(
                            name=name,
                            kind=kind,
                            dtype=dtype,
                            layout=dict(format="dense", shape=list(column.shape[1:]), size=row_bytes),
                        )
                    )
                    columns.append(_tensor_rows(column))
                    continue
                schema.append(
                    dict(
                        name=name,
                        kind=kind,
                        dtype=dtype,
                        shapes=[list(column.shape[1:])] * count,
                        sizes=[row_bytes] * count,
                    )
                )
                columns.append(_DenseColumn(_tensor_rows(column), row_bytes) if column[0].is_contiguous() else column)
                continue
            with tracing.stage("python.prepare.nested_metadata"):
                packed = _packed_jagged(column, count)
                if packed is not None:
                    layout, encoded = packed
                    field = dict(name=name, kind=kind, dtype=dtype)
                    if compact_jagged:
                        # The native plan already validates this representation.
                        # Avoid creating one temporary Python shape list per row.
                        field["layout"] = layout
                    else:
                        field.update(
                            shapes=[[length, *layout["tail"]] for length in layout["lengths"]], sizes=layout["sizes"]
                        )
                    schema.append(field)
                    columns.append(encoded)
                    continue
                rows = list(column.unbind())
                encoded = rows
                shapes = [list(row.shape) for row in rows]
                sizes = [row.numel() * row.element_size() for row in rows]
        elif isinstance(column, (NonTensorStack, list)):
            kind, dtype = "object", "msgpack"
            with tracing.stage("python.prepare.object_list"):
                values = column.tolist() if isinstance(column, NonTensorStack) else column
            with tracing.stage("python.prepare.object_pack") as scope:
                if all(type(value) is str for value in values):
                    encoded = _rust._StringColumn(values)
                    sizes = encoded.sizes()
                    scope.set_bytes(sum(sizes))
                    schema.append(dict(name=name, kind=kind, dtype=dtype, shapes=[()] * len(sizes), sizes=sizes))
                    columns.append(encoded)
                    continue
                encoded = [msgpack.packb(_plain(value), use_bin_type=True) for value in values]
                scope.set_bytes(sum(map(len, encoded)))
            # Empty object shapes are immutable metadata, never per-row state.
            # MessagePack still emits the same arrays on the legacy wire path.
            shapes = [()] * len(encoded)
            sizes = [len(row) for row in encoded]
        else:
            raise NotImplementedError(f"unsupported column type: {type(column).__name__}")
        schema.append(dict(name=name, kind=kind, dtype=dtype, shapes=shapes, sizes=sizes))
        columns.append(encoded)
    return schema, columns


def _slice_schema(schema, start, stop):
    return [dict(field, shapes=field["shapes"][start:stop], sizes=field["sizes"][start:stop]) for field in schema]


def _chunks(schema, count, limit):
    ranges, start, size = [], 0, 0
    for row in range(count):
        row_size = sum(field["sizes"][row] for field in schema)
        if row_size > limit:
            raise ValueError("one row exceeds chunk_bytes; increase the configured chunk size")
        if size + row_size > limit:
            ranges.append((start, row))
            start, size = row, 0
        size += row_size
    ranges.append((start, count))
    return ranges


@tracing.timed("python.encode", lambda frames: sum(map(len, frames)))
def _encode(columns, start, stop, native=None, *, defer_strings=False):
    strings = [column for column in columns if isinstance(column, _rust._StringColumn)]
    encoded_strings = None
    if strings and native is not None and not defer_strings:
        # Share the owning client's bounded pool across all string fields in
        # this admitted chunk. Helpers/callbacks without a client retain the
        # same wire codec below; creating a per-callback pool adds contention.
        with tracing.stage("python.encode.object_pack") as scope:
            packed = native.encode_strings(strings, start, stop)
            scope.set_bytes(sum(map(len, packed)))
            encoded_strings = iter(packed)
    payload = []
    for column in columns:
        if isinstance(column, _DenseColumn):
            payload.append(np.ascontiguousarray(column.values[start:stop]).reshape(-1))
        elif isinstance(column, _VariableColumn):
            payload.append(column.values[column.offsets[start] : column.offsets[stop]])
        elif isinstance(column, _RowColumn):
            payload.append(b"".join(column.values[start:stop]))
        elif isinstance(column, _rust._StringColumn):
            if defer_strings:
                # Native routing reads these immutable owners directly into its
                # protected snapshot. Helpers/callback serialization still need
                # actual bytes; they use the same MessagePack encoder below.
                payload.append(column.chunk(start, stop))
            elif encoded_strings is not None:
                payload.append(next(encoded_strings))
            else:
                with tracing.stage("python.encode.object_pack") as scope:
                    packed = column.encode(start, stop)
                    scope.set_bytes(len(packed))
                    payload.append(packed)
        elif isinstance(column, torch.Tensor):
            payload.append(_tensor_view(column[start:stop]))
        else:
            with tracing.stage("python.encode.variable_join") as scope:
                packed = b"".join(
                    _tensor_bytes(row) if isinstance(row, torch.Tensor) else row for row in column[start:stop]
                )
                scope.set_bytes(len(packed))
                payload.append(packed)
    return payload


@tracing.timed("python.decode")
def _decode(schema, payload, count, native=None):
    return TensorDict(_decode_fields(schema, payload, count, native), batch_size=[count])


def _decode_fields(schema, payload, count, native=None):
    fields = {}
    for field, blob in zip(schema, payload, strict=True):
        if "layout" in field:
            layout = field["layout"]
            if layout["format"] == "dense":
                if field["kind"] != "tensor" or len(blob) != count * layout["size"]:
                    raise RuntimeError("invalid payload layout in server response")
                shape = [count, *layout["shape"]]
                dtype = getattr(torch, field["dtype"])
                fields[field["name"]] = (
                    torch.from_numpy(blob).view(dtype).reshape(shape) if len(blob) else torch.empty(shape, dtype=dtype)
                )
                continue
            if layout["format"] == "object":
                if field["kind"] != "object" or field["dtype"] != "msgpack":
                    raise RuntimeError("invalid payload layout in server response")
                field = dict(field, shapes=[()] * count, sizes=layout["sizes"])
            elif layout["format"] == "jagged":
                # Native metadata already has a shared tail. Do not recreate
                # one short-lived shape list per row just to extract it again.
                # Counts, byte lengths and dtype still receive full validation.
                with tracing.stage("python.decode.nested_assemble", len(blob)):
                    fields[field["name"]] = _decode_jagged_layout(field, blob, count)
                continue
            elif layout["format"] == "variable":
                field = dict(field, shapes=layout["shapes"], sizes=layout["sizes"])
            else:
                raise RuntimeError("unsupported native column layout")
        if len(field["shapes"]) != count or len(field["sizes"]) != count or sum(field["sizes"]) != len(blob):
            raise RuntimeError("invalid payload layout in server response")
        if field["kind"] == "tensor" and all(shape == field["shapes"][0] for shape in field["shapes"]):
            shape = [count, *field["shapes"][0]]
            dtype = getattr(torch, field["dtype"])
            fields[field["name"]] = (
                torch.from_numpy(blob).view(dtype).reshape(shape) if len(blob) else torch.empty(shape, dtype=dtype)
            )
            continue
        if field["kind"] == "tensor":
            with tracing.stage("python.decode.nested_assemble", len(blob)):
                packed = _decode_packed_jagged(field, blob)
            if packed is not None:
                fields[field["name"]] = packed
                continue
        if field["kind"] == "object":
            with tracing.stage("python.decode.object_unpack") as scope:
                # Native client presence selects resource ownership, not data
                # semantics. Both paths share framing/strict UTF-8 validation;
                # the client additionally admits eligible rows to its own pool.
                # None means generic MessagePack objects, decoded below so
                # bytes/lists/dicts retain their existing types and errors.
                decoder = _rust if native is None else native
                rows = decoder.decode_strings(blob, field["sizes"])
                if rows is not None:
                    scope.set_bytes(len(blob))
            if rows is not None:
                with tracing.stage("python.decode.object_assemble", len(blob)):
                    # Build independent row metadata in one batch. The public
                    # constructor keeps normal NonTensorStack indexing and mutation.
                    metadata = TensorDict({}, batch_size=[count]).unbind(0)
                    fields[field["name"]] = NonTensorStack(
                        *(
                            NonTensorData.from_tensordict(row, {"data": value})
                            for row, value in zip(metadata, rows, strict=True)
                        )
                    )
                continue
        offset, rows = 0, []
        stage = "python.decode.object_unpack" if field["kind"] == "object" else "python.decode.tensor_rows"
        with tracing.stage(stage, len(blob)):
            for size, shape in zip(field["sizes"], field["shapes"], strict=True):
                raw = blob[offset : offset + size]
                offset += size
                if field["kind"] == "object":
                    rows.append(_unpack_object(raw))
                else:
                    dtype = getattr(torch, field["dtype"])
                    rows.append(
                        torch.from_numpy(raw).view(dtype).reshape(shape) if size else torch.empty(shape, dtype=dtype)
                    )
        if len(rows) != count or offset != len(blob):
            raise RuntimeError("invalid payload layout in server response")
        if field["kind"] == "tensor":
            with tracing.stage("python.decode.nested_assemble", len(blob)):
                fields[field["name"]] = torch.nested.as_nested_tensor(rows, layout=torch.jagged)
        else:
            with tracing.stage("python.decode.object_assemble", len(blob)):
                fields[field["name"]] = NonTensorStack.from_list(rows)
    return fields


def _decode_packed_jagged(field, blob):
    """Build a view over the private output column, without per-row cat/copies."""
    shapes, sizes = field["shapes"], field["sizes"]
    if not shapes or not shapes[0]:
        return None
    tail = shapes[0][1:]
    if any(not shape or shape[1:] != tail for shape in shapes):
        return None
    dtype = getattr(torch, field["dtype"])
    itemsize = torch.empty((), dtype=dtype).element_size()
    stride = prod(tail) * itemsize
    lengths = [shape[0] for shape in shapes]
    if any(size != length * stride for size, length in zip(sizes, lengths, strict=True)):
        raise RuntimeError("invalid payload layout in server response")
    return _jagged_tensor(blob, dtype, tail, lengths)


def _decode_jagged_layout(field, blob, count):
    layout = field["layout"]
    tail, lengths, sizes = layout["tail"], layout["lengths"], layout["sizes"]
    if (
        field["kind"] != "tensor"
        or len(tail) >= 32
        or len(lengths) != count
        or len(sizes) != count
        or any(type(n) is not int or n < 0 for values in (tail, lengths, sizes) for n in values)
    ):
        raise RuntimeError("invalid payload layout in server response")
    dtype = getattr(torch, field["dtype"])
    stride = prod(tail) * torch.empty((), dtype=dtype).element_size()
    if sum(sizes) != len(blob) or any(size != length * stride for size, length in zip(sizes, lengths, strict=True)):
        raise RuntimeError("invalid payload layout in server response")
    # The general decoder returns dense tensors for equal row shapes. Keep that
    # behavior even when a caller provides the alternative compact encoding.
    if lengths and all(length == lengths[0] for length in lengths):
        shape = [count, lengths[0], *tail]
        return torch.from_numpy(blob).view(dtype).reshape(shape) if len(blob) else torch.empty(shape, dtype=dtype)
    return _jagged_tensor(blob, dtype, tail, lengths)


def _jagged_tensor(blob, dtype, tail, lengths):
    # Both compact and general validated metadata use the same public Torch
    # construction and retain the private output allocation through the view.
    offsets = [0]
    for length in lengths:
        offsets.append(offsets[-1] + length)
    values = (
        torch.from_numpy(blob).view(dtype).reshape(offsets[-1], *tail)
        if len(blob)
        else torch.empty((offsets[-1], *tail), dtype=dtype)
    )
    return torch.nested.nested_tensor_from_jagged(values, torch.tensor(offsets, dtype=torch.int64))


class Client:
    """Concurrent native client backed by bounded, persistent RPC workers."""

    def __init__(
        self,
        endpoint,
        backend="zmq",
        concurrency=8,
        timeout=5.0,
        chunk_bytes=64 * 1024**2,
        *,
        pipeline_depth=None,
        inflight_bytes=None,
        connection_budget=None,
        copy_concurrency=None,
        cache_bytes=None,
        connection_mode="lazy",
    ):
        started = perf_counter()
        if connection_mode not in ("lazy", "ready"):
            raise ValueError("connection_mode must be 'lazy' or 'ready'")
        if type(chunk_bytes) is not int or not 1 <= chunk_bytes <= 128 * 1024**2:
            raise ValueError("chunk_bytes must be an integer in 1..128 MiB")
        self._chunk_bytes = chunk_bytes
        endpoints = [endpoint] if isinstance(endpoint, str) else list(endpoint)
        if type(concurrency) is not int or not 1 <= concurrency <= 64:
            raise ValueError("concurrency must be an integer in 1..64")
        if not endpoints:
            raise ValueError("expected nonempty distinct storage endpoints")
        if connection_budget is None and backend == "ucx":
            connection_budget = max(len(endpoints), concurrency)
        connections = concurrency
        if connection_budget is not None:
            if (
                type(connection_budget) is not int
                or not len(endpoints) <= connection_budget <= len(endpoints) * concurrency
            ):
                raise ValueError("connection_budget must be an integer in endpoint_count..endpoint_count*concurrency")
            # Cover every endpoint without multiplying UCX contexts/workers by
            # the number of chunks. Additional chunks queue on persistent pools.
            connections = min(concurrency, connection_budget // len(endpoints))
        self._connections_per_endpoint = connections
        self._connection_budget = connections * len(endpoints)
        if copy_concurrency is None:
            copy_concurrency = min(concurrency, _rust.available_parallelism())
        if type(copy_concurrency) is not int or not 1 <= copy_concurrency <= 64:
            raise ValueError("copy_concurrency must be an integer in 1..64")
        self._copy_concurrency = copy_concurrency
        enabled = backend == "ucx" or pipeline_depth is not None or inflight_bytes is not None
        if pipeline_depth is None:
            pipeline_depth = (
                min(concurrency, max(1, _rust.available_parallelism() // len(endpoints))) if backend == "ucx" else 1
            )
        if type(pipeline_depth) is not int or not 1 <= pipeline_depth <= concurrency:
            raise ValueError("pipeline_depth must be an integer in 1..concurrency")
        if inflight_bytes is None:
            inflight_bytes = pipeline_depth * chunk_bytes
        if type(inflight_bytes) is not int or inflight_bytes < chunk_bytes:
            raise ValueError("inflight_bytes must be an integer >= chunk_bytes")
        if cache_bytes is None:
            cache_bytes = 256 * 1024**2
        if type(cache_bytes) is not int or not 0 <= cache_bytes <= 2**63 - 1:
            raise ValueError("cache_bytes must be a nonnegative integer fitting a signed 64-bit size")
        self._cache_bytes = cache_bytes
        self._native = _rust.Client(
            backend,
            endpoints,
            connections,
            timeout,
            copy_concurrency,
            concurrency,
            cache_bytes,
        )
        prepared = self._native.prepare_connections() if connection_mode == "ready" else 0
        self._startup_metrics = {
            "direct_rma": self._native.direct_rma,
            "connection_mode": connection_mode,
            "prepared_connections": prepared,
            "concurrency": concurrency,
            "connections_per_endpoint": connections,
            "pipeline_depth": pipeline_depth if enabled else None,
            "inflight_bytes": inflight_bytes if enabled else None,
            "copy_concurrency": copy_concurrency,
            "seconds": perf_counter() - started,
        }
        self._chunk_budget = ChunkBudget(inflight_bytes, pipeline_depth, timeout) if enabled else None

    def _for_endpoint(self, index):
        """Bind placement while retaining the owning client's shared lifecycle."""
        client = copy(self)
        client._native = self._native.endpoint(index)
        return client

    @property
    def startup_metrics(self):
        """Constructor time and prepared owners, including UCX receive windows in ready mode."""
        return dict(self._startup_metrics)

    def _run_chunks(self, ranges, schema, call, consume, *, submitted=False):
        plans = [(start, stop, sum(sum(field["sizes"][start:stop]) for field in schema)) for start, stop in ranges]
        self._run_plans(plans, call, consume, submitted=submitted)

    def _run_plans(self, plans, call, consume, *, submitted=False):

        def run(call, consume):
            if self._chunk_budget is None:
                for start, stop, _ in plans:
                    value = call(start, stop)
                    consume(value.result() if submitted else value)
            else:
                runner = run_submissions if submitted else run_chunks
                runner(call, consume, plans, self._chunk_budget)

        context = _rust.trace_context(None)
        if context is None:
            run(call, consume)
            return
        # Worker TLS must carry the originating API and chunk, including on the
        # consumer thread. Each scope restores TLS before a worker is reused.
        indices = {start: index for index, (start, _, _) in enumerate(plans)}

        def traced_call(start, stop):
            chunk_context = list(context)
            chunk_context[3] = indices[start]
            with _rust.trace_scope("python.chunk", context=chunk_context):
                value = call(start, stop)
                return _TracedTicket(value, chunk_context) if submitted else (chunk_context, value)

        def traced_consume(result):
            chunk_context, value = result
            with _rust.trace_scope("python.consume_chunk", context=chunk_context):
                consume(value)

        run(traced_call, traced_consume)

    @tracing.timed("python.call")
    def _call(self, op, partition="", keys=(), payload=(), **metadata):
        frames = self._native.request(_request_frames(op, partition, keys, payload, metadata))
        return _response(frames, op, metadata.get("callback") is not None)

    @tracing.timed("python.submit_put")
    def _submit_put(self, partition, keys, payload, **metadata):
        return _PendingPut(self._native.submit(_request_frames("put", partition, keys, payload, metadata)))

    def ping(self):
        """Return the native protocol version after a real network round trip."""
        return self._call("ping")[0]["data"]

    def _storage_stats(self, partition=""):
        """Read native snapshots in endpoint order without fetching payloads."""
        return self._call("stats", partition)[0]["data"]

    def close(self):
        """Close pooled connections; subsequent requests fail."""
        if self._chunk_budget is not None:
            self._chunk_budget.close()
        self._native.close()

    def kv_batch_put(self, keys, partition_id, fields=None, tags=None, data_parser=None):
        if fields is not None and not isinstance(fields, TensorDict):
            raise ValueError("fields must be a TensorDict with batch_size == len(keys)")
        return self._put_columns(keys, partition_id, fields, tags, data_parser)

    @tracing.api("api.put")
    def _put_columns(self, keys, partition_id, fields=None, tags=None, data_parser=None):
        # Storage routing already supplies selected row views. Keep them until
        # native admission instead of packing each unit's entire tensor column.
        if data_parser is not None and not callable(data_parser):
            raise TypeError("data_parser must be callable")
        keys = _keys(keys)
        if tags is not None:
            if len(tags) != len(keys) or any(type(tag) is not dict for tag in tags):
                raise ValueError("one metadata dict is required per key")
            tags = [_plain(tag) for tag in tags]
        # Dense rows may have gaps after routing. Native snapshots remain chunk
        # bounded; default ZMQ retains per-call sequential admission.
        native_batch = (
            self._chunk_budget is not None
            and isinstance(partition_id, str)
            and (
                fields is None
                or isinstance(fields, (TensorDict, dict))
                and (isinstance(fields, dict) or list(fields.batch_size) == [len(keys)])
                and all(
                    isinstance(column, torch.Tensor) and not column.is_nested and column[0].is_contiguous()
                    for column in fields.values()
                )
            )
        )
        if native_batch:
            layouts, sources = _prepare(fields, len(keys), compact=True)
            if not layouts and tags is None:
                raise ValueError("put requires fields or tags")
            return self._put_native_batch(keys, partition_id, layouts, sources, tags, data_parser)
        schema, columns = _prepare(
            fields, len(keys), compact_jagged=(self._chunk_budget is not None and isinstance(partition_id, str))
        )
        if not schema and tags is None:
            raise ValueError("put requires fields or tags")
        if (
            self._chunk_budget is not None
            and isinstance(partition_id, str)
            and all(
                isinstance(column, (_DenseColumn, _VariableColumn, _RowColumn, _rust._StringColumn))
                for column in columns
            )
        ):
            # Packed jagged values and immutable string owners already describe
            # every row without an eager whole-batch payload copy. Pass one
            # native plan, then snapshot only admitted rows under the GIL.
            # Generic objects/strided normalization remain chunk bounded below;
            # no workload-name dispatch or changed parser semantics.
            layouts, sources = [], []
            for field, column in zip(schema, columns, strict=True):
                layout = {name: field[name] for name in ("name", "kind", "dtype")}
                if isinstance(column, _DenseColumn):
                    layout["layout"] = dict(format="dense", shape=field["shapes"][0], size=column.row_bytes)
                    sources.append(column.values)
                elif isinstance(column, _VariableColumn):
                    layout["layout"] = field["layout"]
                    sources.append(column.values)
                elif isinstance(column, _RowColumn):
                    layout["layout"] = dict(format="variable", shapes=field["shapes"], sizes=field["sizes"])
                    sources.append(column.values)
                else:
                    layout["layout"] = dict(format="object", sizes=field["sizes"])
                    sources.append(column)
                layouts.append(layout)
            return self._put_native_batch(keys, partition_id, layouts, sources, tags, data_parser)
        # A generic object or strided column can force the shared legacy path.
        # Expand metadata only then, retaining the same chunk/parser boundaries
        # without preparing any payload twice or normalizing a whole batch.
        for index, field in enumerate(schema):
            if "layout" in field:
                layout = field["layout"]
                schema[index] = {name: field[name] for name in ("name", "kind", "dtype")}
                schema[index].update(
                    shapes=[[length, *layout["tail"]] for length in layout["lengths"]], sizes=layout["sizes"]
                )
        ranges = _chunks(schema, len(keys), self._chunk_bytes)
        callback = cloudpickle.dumps(data_parser) if data_parser is not None and schema else None
        if callback is not None and len(ranges) != 1:
            raise ValueError("parser requests must fit one transfer block to preserve per-SU callback semantics")
        result_tags, names = [], set()

        def put_chunk(start, stop):
            return self._submit_put(
                partition_id,
                keys[start:stop],
                _encode(columns, start, stop, self._native, defer_strings=True),
                fields=_slice_schema(schema, start, stop),
                tags=None if tags is None else tags[start:stop],
                callback=callback,
            )

        def consume(response):
            result_tags.extend(response["tags"])
            names.update(response["data"])

        self._run_chunks(ranges, schema, put_chunk, consume, submitted=True)
        return sorted(names)

    def _put_native_batch(self, keys, partition, layouts, sources, tags, parser):
        callback = cloudpickle.dumps(parser) if parser is not None and layouts else None
        metadata = msgpack.packb(
            dict(keys=keys, partition=partition, columns=layouts, tags=tags, callback=callback), use_bin_type=True
        )
        result_tags, names = self._native.put_batch(
            metadata,
            sources,
            self._chunk_budget._native,
            self._chunk_bytes,
        )
        return names

    @tracing.api("api.get")
    def kv_batch_get(self, keys, partition_id, select_fields=None, data_parser=None, parser_args=None):
        keys = _keys(keys)
        if data_parser is not None:
            if not callable(data_parser):
                raise TypeError("data_parser must be callable")
            if parser_args is not None and (not isinstance(parser_args, list) or len(parser_args) != len(keys)):
                raise ValueError("parser_args must match keys")
            return self._get_with_parser(keys, partition_id, select_fields, data_parser, parser_args)
        if parser_args is not None:
            raise ValueError("parser_args requires data_parser")
        batch = self._native.prepare_get(keys, partition_id, _names(select_fields), self._chunk_bytes)
        if self._chunk_budget is not None and batch.has_column_groups():
            # Each group is sealed by the same output ownership rules as the
            # complete batch. Decode on the caller while other admitted groups
            # transfer; keep one read lease and defer errors until network drain.
            def decode_group(schema, payload):
                with tracing.stage("python.decode"):
                    return _decode_fields(msgpack.unpackb(schema, raw=False), payload, len(keys), self._native)

            groups = batch.execute_decoded(self._chunk_budget._native, decode_group)
            with tracing.stage("python.decode"):
                return TensorDict(
                    {name: value for group in groups for name, value in group.items()}, batch_size=[len(keys)]
                )
        # Layout, physical ordering, request metadata and output validation stay
        # native. Existing per-client credit still covers receive and final copy.
        if self._chunk_budget is None:
            self._run_plans(batch.plans(), lambda index, _: self._get_native_chunk(batch, index), lambda _: None)
        else:
            batch.execute_all(self._chunk_budget._native)
        schema, payload = batch.finish()
        return _decode(msgpack.unpackb(schema, raw=False), payload, len(keys), self._native)

    @tracing.timed("python.call")
    def _get_native_chunk(self, batch, index):
        batch.execute(index)

    def _get_with_parser(self, keys, partition, select_fields, parser, args):
        layout, _ = self._call("layout", partition, keys, select_fields=_names(select_fields))
        names = [field["name"] for field in layout["fields"]]
        ranges = _chunks(layout["fields"], len(keys), self._chunk_bytes)
        if len(ranges) != 1:
            raise ValueError("parser requests must fit one transfer block to preserve per-SU callback semantics")
        callback = cloudpickle.dumps(parser)
        encoded_args = None if args is None else [cloudpickle.dumps(value) for value in args]
        response, payload = self._call(
            "get",
            partition,
            keys,
            select_fields=names,
            callback=callback,
            parser_args=encoded_args,
        )
        if response["keys"] != keys or {field["name"] for field in response["fields"]} != set(names):
            raise RuntimeError("data_parser response changed keys or fields")
        return _decode(response["fields"], payload, len(keys), self._native)

    def kv_list(self, partition_id=None):
        return self._call("list", partition_id or "")[0]["data"]

    def kv_exists(self, keys, partition_id):
        return self._call("exists", partition_id, _keys(keys))[0]["data"]

    def kv_describe(self, keys, partition_id):
        return self._call("describe", partition_id, _keys(keys))[0]["data"]

    def kv_clear(self, keys, partition_id, fields=None):
        self._call("clear", partition_id, _keys(keys), select_fields=_names(fields))
