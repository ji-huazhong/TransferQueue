# SPDX-License-Identifier: Apache-2.0
"""User callback boundary; the Rust service owns state, locking and publication."""

import cloudpickle
import msgpack
import torch

from .client import _decode, _plain, _tensor_bytes, _unpack_object


def _rows(field, payload):
    count = len(field["sizes"])
    if not count:
        return []
    if field["kind"] == "object":
        result, offset = [], 0
        for size in field["sizes"]:
            result.append(_unpack_object(payload[offset : offset + size]))
            offset += size
        return result
    column = _decode([field], [payload], count)[field["name"]]
    return list(column.unbind())


def merge_values(callback, schema, payload, previous_schema, previous_payload, held):
    merge = cloudpickle.loads(callback)
    plan = None
    if isinstance(merge, tuple):
        merge, plan = merge
    if not callable(merge):
        raise TypeError("merge_fn must be callable")
    fields = msgpack.unpackb(schema, raw=False)
    previous = msgpack.unpackb(previous_schema, raw=False)
    columns = {}
    for field, data, old_field, old_data, present in zip(
        fields, payload, previous, previous_payload, held, strict=True
    ):
        old_rows = iter(_rows(old_field, old_data))
        new_rows = _rows(field, data)
        columns[field["name"]] = [
            merge(next(old_rows), value) if exists else value for value, exists in zip(new_rows, present, strict=True)
        ]
        if plan is not None and plan[field["name"]]["is_non_tensor"] is not None:
            from transfer_queue.storage.simple_storage import _check_value_type

            column = plan[field["name"]]
            for value in columns[field["name"]]:
                _check_value_type(field["name"], value, not column["is_non_tensor"], column["dtype"])
    return _encode_columns(columns)


def read_rows(schema, payload, callback, arguments):
    """Linked rows can combine tensor and object values in the same logical column."""
    from transfer_queue.storage.simple_storage import _apply_data_parser

    data = {}
    for fields, frames in zip(msgpack.unpackb(schema, raw=False), payload, strict=True):
        for field, frame in zip(fields, frames, strict=True):
            data.setdefault(field["name"], []).append(_rows(field, frame)[0])
    if callback is not None:
        args = msgpack.unpackb(arguments, raw=False)
        args = None if args is None else [cloudpickle.loads(value) for value in args]
        data = _apply_data_parser(data, cloudpickle.loads(callback), args)
    return cloudpickle.dumps(data)


def parse_values(callback, schema, payload, arguments, reading, count):
    parser = cloudpickle.loads(callback)
    if not callable(parser):
        raise TypeError("data_parser must be callable")
    fields = msgpack.unpackb(schema, raw=False)
    data = {}
    for field, blob in zip(fields, payload, strict=True):
        if not reading and field["kind"] == "tensor" and all(s == field["shapes"][0] for s in field["shapes"]):
            data[field["name"]] = _decode([field], [blob], count)[field["name"]]
        else:
            data[field["name"]] = _rows(field, blob)
    names = set(data)
    if reading:
        encoded_args = msgpack.unpackb(arguments, raw=False)
        if encoded_args is not None and len(encoded_args) != count:
            raise ValueError("parser_args must match keys")
        args = None if encoded_args is None else [cloudpickle.loads(value) for value in encoded_args]
        data = parser(data, args)
    else:
        parser(data)
    if not isinstance(data, dict) or set(data) != names:
        raise ValueError("data_parser must preserve field names")
    columns = {}
    for name, values in data.items():
        if len(values) != count:
            raise ValueError("data_parser must preserve the number of rows")
        columns[name] = list(values.unbind()) if isinstance(values, torch.Tensor) else list(values)
    return _encode_columns(columns)


def _encode_columns(columns):
    result_fields, result_payload = [], []
    for name, values in columns.items():
        is_tensor = isinstance(values[0], torch.Tensor)
        dtype = str(values[0].dtype).removeprefix("torch.") if is_tensor else "msgpack"
        encoded, shapes = [], []
        for value in values:
            if isinstance(value, torch.Tensor) != is_tensor or (
                is_tensor and str(value.dtype).removeprefix("torch.") != dtype
            ):
                raise TypeError("callback results in one field must keep the same type and dtype")
            encoded.append(_tensor_bytes(value) if is_tensor else msgpack.packb(_plain(value), use_bin_type=True))
            shapes.append(list(value.shape) if is_tensor else [])
        result_fields.append(
            dict(
                name=name,
                kind="tensor" if is_tensor else "object",
                dtype=dtype,
                shapes=shapes,
                sizes=[len(row) for row in encoded],
            )
        )
        result_payload.append(b"".join(encoded))
    return msgpack.packb(result_fields, use_bin_type=True), result_payload
