# SPDX-License-Identifier: Apache-2.0

import os

import pytest
import torch
from tensordict import TensorDict

from transfer_queue.storage.payload_transfer import Operation, RequestHeader, TransferError

pytest.importorskip("transfer_queue._rust")

from transfer_queue.rust.client import Client
from transfer_queue.rust.storage import NativePayloadTransfer, NativeStorageData


@pytest.mark.parametrize("dtype", [torch.int32, torch.float64])
def test_tensor_row_views_retain_distinct_storages_and_shared_slices(dtype):
    import numpy as np

    from transfer_queue.rust.client import _tensor_row_views

    first = torch.arange(32, dtype=dtype)
    alias = torch.from_numpy(first.numpy())
    second = first.clone() + 100
    rows = [first[8:8], first[7:12], second[3:5], alias[7:12], second[3:3], first[7:12]]
    views = _tensor_row_views(rows)
    first.add_(10)
    expected = [row.view(torch.uint8).numpy().copy() for row in rows]
    del rows, first, alias, second
    for actual, wanted in zip(views, expected, strict=True):
        np.testing.assert_array_equal(actual, wanted)


def test_profiled_batch_get_records_storage_tensor_wrapping(tmp_path):
    import subprocess
    import sys
    import textwrap

    # Tracing initializes once per process; use a fresh process to exercise
    # the enabled native recorder instead of the disabled context manager.
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            textwrap.dedent("""
                import asyncio
                import json
                from pathlib import Path
                import torch
                from transfer_queue import _rust
                from transfer_queue.rust.storage import NativePayloadTransfer, NativeStorageData

                async def run():
                    owner = NativeStorageData(8, {"transport": "zmq"})
                    transfer = NativePayloadTransfer({"unit": owner.peer_info})
                    try:
                        owner.put_data({"x": torch.tensor([[1, 2], [3, 4]])}, [0, 1])
                        result = await transfer.get_batch(
                            [(owner.peer_info, [1, 0, 1], [0, 1, 2])], ["x"]
                        )
                        assert result["x"].is_nested
                        assert [row.tolist() for row in result["x"].unbind()] == [[3, 4], [1, 2], [3, 4]]
                        result["x"][0].zero_()
                        assert result["x"][2].tolist() == [3, 4]
                    finally:
                        transfer.shutdown()
                        owner.close()
                    records = [json.loads(line) for line in Path(_rust.trace_flush()).read_text().splitlines()]
                    assert any(row.get("n") == "python.decode.storage_tensors" for row in records)
                    assert records[-1]["dropped"] == 0 and records[-1]["error"] is None

                assert _rust.trace_enabled()
                asyncio.run(run())
            """),
        ],
        env={**os.environ, "TQ_TRACE_DIR": str(tmp_path), "TQ_TRACE_START_PAUSED": "0"},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stderr


@pytest.fixture
def storage():
    data = NativeStorageData(8, {"transport": "zmq"})
    transfer = NativePayloadTransfer({"unit": data.peer_info})
    yield data, transfer
    transfer.shutdown()
    data.close()


def test_partial_endpoint_binding_closes_shared_owner(monkeypatch):
    from transfer_queue.rust import storage as native_storage

    stores = [NativeStorageData(8, {"transport": "zmq"}) for _ in range(2)]
    created = []
    original = native_storage.Client._for_endpoint

    def bind(client, index):
        if index:
            raise RuntimeError("endpoint binding failed")
        created.append(client)
        return original(client, index)

    monkeypatch.setattr(native_storage.Client, "_for_endpoint", bind)
    try:
        with pytest.raises(RuntimeError, match="endpoint binding failed"):
            NativePayloadTransfer({str(i): store.peer_info for i, store in enumerate(stores)}, connection_mode="ready")
        with pytest.raises(RuntimeError, match="closed"):
            created[0].kv_list()
    finally:
        for store in stores:
            store.close()


@pytest.mark.parametrize(
    "transport",
    ["zmq", pytest.param("ucx", marks=pytest.mark.skipif(os.environ.get("TQ_TEST_UCX") != "1", reason="requires RDMA"))],
)
@pytest.mark.asyncio
async def test_multiple_endpoints_share_resources_and_keep_explicit_placement(transport):
    stores = [NativeStorageData(8, {"transport": transport}) for _ in range(2)]
    transfer = NativePayloadTransfer({str(i): store.peer_info for i, store in enumerate(stores)}, connection_mode="ready")
    try:
        assert len(transfer._owners) == 1
        owner = transfer._owners[0]
        assert all(client._chunk_budget is owner._chunk_budget for client in transfer._clients.values())
        for i, store in enumerate(stores):
            await transfer.request(store.peer_info, RequestHeader(Operation.PUT, {"global_indexes": [0]}),
                                   send={"x": torch.tensor([[i + 11]])})
        result = await transfer.get_batch([(store.peer_info, [0, 0], [i, i + 2]) for i, store in enumerate(stores)], ["x"])
        assert [row.item() for row in result["x"].unbind()] == [11, 12, 11, 12]
        result["x"][0].fill_(-1)
        assert result["x"][2].item() == 11
        for i, store in enumerate(stores):
            assert store.get_data(["x"], [0])["x"][0].item() == i + 11
    finally:
        transfer.shutdown()
        for store in stores:
            store.close()


async def request(storage, operation, indexes, data=None, **params):
    owner, transfer = storage
    return await transfer.request(
        owner.peer_info, RequestHeader(operation, {"global_indexes": indexes, **params}), send=data
    )


@pytest.mark.asyncio
async def test_native_columns_parsers_and_repeated_rows(storage):
    await request(storage, Operation.PUT, [0, 1], {"x": torch.tensor([[1], [2]]), "obj": [{"x": (1, 2)}, {3, 4}]})
    result = await request(storage, Operation.GET, [1, 0, 1], fields=["x", "obj"])
    assert [value.item() for value in result.payload["x"]] == [2, 1, 2]
    assert result.payload["obj"] == [{3, 4}, {"x": (1, 2)}, {3, 4}]
    await request(storage, Operation.PUT, [0, 0], {"x": torch.tensor([[7], [8]])})
    assert storage[0].get_data(["x"], [0])["x"][0].item() == 8

    def parser(columns, args):
        return {"x": [value + extra for value, extra in zip(columns["x"], args, strict=True)]}

    result = await request(storage, Operation.GET, [0, 1], fields=["x"], data_parser=parser, parser_args=[2, 3])
    assert [value.item() for value in result.payload["x"]] == [10, 5]


@pytest.mark.asyncio
async def test_native_nested_views_store_only_selected_tensor_values(storage):
    backing = torch.arange(16384, dtype=torch.float32)
    rows = [backing[8:16], backing[128:144]]
    await request(storage, Operation.PUT, [0, 1], {"x": rows})
    owner = storage[0]
    column = owner.client.kv_batch_get(["1", "0", "1"], owner.partition)["x"]
    assert isinstance(column, torch.Tensor)
    assert column.is_nested
    assert column.values().numel() == 40
    for actual, expected in zip(column.unbind(), [rows[1], rows[0], rows[1]], strict=True):
        torch.testing.assert_close(actual, expected)
    column.values().zero_()
    torch.testing.assert_close(owner.get_data(["x"], [0])["x"][0], rows[0])


@pytest.mark.asyncio
@pytest.mark.parametrize("transposed", [False, True])
async def test_native_routed_nested_views_preserve_parser_lists(storage, transposed):
    from transfer_queue.storage import AsyncSimpleStorageManager

    values = torch.arange(72).reshape(12, 6)[:, ::2]
    column = torch.nested.nested_tensor_from_jagged(
        values, offsets=torch.tensor([1, 4, 8, 12]), lengths=torch.tensor([0, 2, 3])
    )
    if transposed:
        column = column.transpose(1, 2)
    expected = [row.clone() + 1 for row in column.unbind()]
    routed = AsyncSimpleStorageManager._routing_columns(TensorDict({"x": column}, batch_size=[3]))
    selected = AsyncSimpleStorageManager._select_by_positions(routed["x"], [2, 0, 1])

    def parser(columns):
        assert isinstance(columns["x"], list)
        columns["x"] = [row + 1 for row in columns["x"]]
        return columns

    await request(storage, Operation.PUT, [2, 0, 1], {"x": selected}, data_parser=parser)
    values.fill_(-1)
    result = await request(storage, Operation.GET, [1, 0, 2, 1], fields=["x"])
    for actual, index in zip(result.payload["x"], [1, 0, 2, 1], strict=True):
        torch.testing.assert_close(actual, expected[index])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "transport",
    [
        "zmq",
        pytest.param("ucx", marks=pytest.mark.skipif(os.environ.get("TQ_TEST_UCX") != "1", reason="requires RDMA")),
    ],
)
async def test_routed_tensor_views_and_object_rows_preserve_parser_values(transport):
    from tensordict import NonTensorStack

    from transfer_queue.storage import AsyncSimpleStorageManager

    owner = NativeStorageData(8, {"transport": transport})
    transfer = NativePayloadTransfer({"unit": owner.peer_info})
    values = [{"text": "数据"}, {"text": ""}, {"text": "third"}]
    batch = TensorDict({"x": torch.arange(3)[:, None], "obj": NonTensorStack(*values)}, batch_size=[3])
    columns = AsyncSimpleStorageManager._routing_columns(batch)
    selected = {
        name: AsyncSimpleStorageManager._select_by_positions(column, [2, 0, 1]) for name, column in columns.items()
    }

    def parser(data):
        assert isinstance(data["obj"], list)
        data["obj"] = [dict(row, parsed=True) for row in data["obj"]]
        return data

    try:
        await request((owner, transfer), Operation.PUT, [2, 0, 1], selected, data_parser=parser)
        result = await request((owner, transfer), Operation.GET, [1, 2, 0, 2], fields=["x", "obj"])
        assert result.payload["obj"] == [dict(values[i], parsed=True) for i in [1, 2, 0, 2]]
        assert [row.item() for row in result.payload["x"]] == [1, 2, 0, 2]
    finally:
        transfer.shutdown()
        owner.close()


@pytest.mark.parametrize("pipeline_depth", [None, 2])
@pytest.mark.parametrize("objects", [False, True])
def test_native_batch_snapshots_strided_rows_with_mixed_columns(pipeline_depth, objects):
    from tensordict import NonTensorStack

    backing = torch.arange(128, dtype=torch.float32).reshape(16, 8)
    selected = backing[1::3, 2:6]
    expected = selected.clone()
    scalars = torch.arange(16)[1::3]
    rows = [torch.arange(length, dtype=torch.int64) for length in range(1, 6)]
    values = [{"index": i} for i in range(5)] if objects else [f"row-{i}" for i in range(5)]
    batch = TensorDict(
        {
            "dense": selected,
            "scalar": scalars,
            "ragged": torch.nested.as_nested_tensor(rows, layout=torch.jagged),
            "object": NonTensorStack(*values),
        },
        batch_size=[5],
    )
    server = NativeStorageData(8, {"transport": "zmq"})
    client = Client(server.server.endpoint, chunk_bytes=128, pipeline_depth=pipeline_depth)
    try:
        client.kv_batch_put([str(i) for i in range(5)], server.partition, batch)
        backing.fill_(-1)
        actual = client.kv_batch_get(["4", "0", "4"], server.partition)
        torch.testing.assert_close(actual.get("dense"), expected[[4, 0, 4]])
        torch.testing.assert_close(actual.get("scalar"), scalars[[4, 0, 4]])
        for got, index in zip(actual.get("ragged").unbind(), [4, 0, 4], strict=True):
            torch.testing.assert_close(got, rows[index])
        assert actual.get("object").tolist() == [values[i] for i in [4, 0, 4]]
    finally:
        client.close()
        server.close()


def test_dense_row_preparation_borrows_strided_source():
    import numpy as np

    from transfer_queue.rust.client import _prepare

    source = torch.arange(128, dtype=torch.float32).reshape(16, 8)[1::3, 2:6]
    _, columns = _prepare(TensorDict({"x": source}, batch_size=[5]), 5, compact=True)
    assert np.shares_memory(columns[0].values, source.numpy())
    assert columns[0].values.shape == (5, 16)
    assert columns[0].values.strides == (96, 1)


@pytest.mark.parametrize("dtype", [torch.uint8, torch.float32, torch.complex64])
def test_routed_tensor_preparation_keeps_selected_views(monkeypatch, dtype):
    import numpy as np

    from transfer_queue.rust import client as native_client

    backing = torch.arange(128).to(dtype)
    other = torch.arange(16, 32).to(dtype)
    rows = [backing[40:49], other[3:5], backing[17:17], backing[40:49]]
    expected = [row.numpy().view("u1").copy() for row in rows]

    def forbid_pack(*args, **kwargs):
        pytest.fail("routed tensor views must not be repacked before chunk admission")

    monkeypatch.setattr(native_client, "_pack_tensor_values", forbid_pack)
    schema, columns = native_client._prepare({"x": rows}, len(rows), compact=True)
    sizes = [length * backing.element_size() for length in (9, 2, 0, 9)]
    assert schema[0]["layout"]["sizes"] == sizes
    assert [row.shape for row in columns[0].values] == [(size,) for size in sizes]
    for source, encoded in zip(rows, columns[0].values, strict=True):
        if source.numel():
            assert np.shares_memory(encoded, source.numpy())
    del rows, backing, other, source
    for encoded, value in zip(columns[0].values, expected, strict=True):
        np.testing.assert_array_equal(encoded, value)


@pytest.mark.parametrize("pipeline_depth", [None, 2])
@pytest.mark.parametrize("wrapped_labels", [False, True])
@pytest.mark.parametrize(
    "transport",
    [
        "zmq",
        pytest.param("ucx", marks=pytest.mark.skipif(os.environ.get("TQ_TEST_UCX") != "1", reason="requires RDMA")),
    ],
)
def test_routed_tensor_views_round_trip_without_whole_column_packing(
    pipeline_depth, wrapped_labels, transport, monkeypatch
):
    from tensordict import NonTensorStack

    from transfer_queue.rust import client as native_client

    backing = torch.arange(128, dtype=torch.float32)
    rows = [backing[40:49], backing[3:5], backing[17:17], backing[40:49]]
    expected = [row.clone() for row in rows]
    dense = torch.arange(32).reshape(8, 4)[::2]
    labels = ["a", "数据", "", "é"]
    owner = NativeStorageData(8, {"transport": transport})
    client = Client(owner.server.endpoint, backend=transport, chunk_bytes=128, pipeline_depth=pipeline_depth)

    def forbid_pack(*args, **kwargs):
        pytest.fail("selected tensor rows were packed before sending")

    monkeypatch.setattr(native_client, "_pack_tensor_values", forbid_pack)
    try:
        client._put_columns(
            ["a", "b", "c", "d"],
            owner.partition,
            {"ragged": rows, "dense": dense, "label": NonTensorStack(*labels) if wrapped_labels else labels},
        )
        backing.fill_(-1)
        actual = client.kv_batch_get(["d", "c", "a", "b", "d"], owner.partition)
        for got, index in zip(actual.get("ragged").unbind(), [3, 2, 0, 1, 3], strict=True):
            torch.testing.assert_close(got, expected[index])
        torch.testing.assert_close(actual.get("dense"), dense[[3, 2, 0, 1, 3]])
        assert actual.get("label").tolist() == [labels[i] for i in [3, 2, 0, 1, 3]]
        with pytest.raises(ValueError, match="TensorDict"):
            client.kv_batch_put(["a"], owner.partition, {"x": torch.ones(1)})
        with pytest.raises(ValueError, match="row count"):
            client._put_columns(["a"], owner.partition, {"x": rows})
    finally:
        client.close()
        owner.close()


def test_segmented_put_checks_row_lengths_before_any_write(storage):
    import numpy as np

    owner = storage[0]
    client = Client(owner.server.endpoint, pipeline_depth=2)
    layout = dict(
        name="x", kind="tensor", dtype="float32", layout=dict(format="variable", shapes=[[1], [2]], sizes=[4, 8])
    )
    try:
        with pytest.raises(ValueError, match="row lengths mismatch"):
            client._put_native_batch(
                ["a", "b"], owner.partition, [layout], [[np.zeros(8, dtype="u1"), np.zeros(4, dtype="u1")]], None, None
            )
        assert client.kv_list(owner.partition) == {owner.partition: {}}
    finally:
        client.close()


@pytest.mark.parametrize("chunk_bytes", [64, 256])
@pytest.mark.parametrize("pipeline_depth", [1, 3])
def test_segmented_put_preserves_mixed_rows_across_chunk_boundaries(chunk_bytes, pipeline_depth):
    owner = NativeStorageData(64, {"transport": "zmq"})
    client = Client(owner.server.endpoint, chunk_bytes=chunk_bytes, pipeline_depth=pipeline_depth)
    backing = torch.arange(512, dtype=torch.int32)
    rows = [backing[i % 11 : i % 11 + i % 7] for i in range(41)]
    other = [backing[100 + i : 101 + i] for i in range(len(rows))]
    expected = [row.clone() for row in rows]
    expected_other = [row.clone() for row in other]
    keys = [str(i) for i in range(len(rows))]
    try:
        client._put_columns(keys, owner.partition, {"ragged": rows, "other": other})
        backing.fill_(-1)
        order = [40, 0, 13, 7, 40, *range(1, 40)]
        actual = client.kv_batch_get([keys[i] for i in order], owner.partition)
        for name, values in (("ragged", expected), ("other", expected_other)):
            for got, index in zip(actual.get(name).unbind(), order, strict=True):
                torch.testing.assert_close(got, values[index])
        assert client._chunk_budget._native.usage() == (0, 0)
    finally:
        client.close()
        owner.close()


@pytest.mark.parametrize("chunk_bytes", [32, 64, 1024])
@pytest.mark.parametrize("pipeline_depth", [None, 2])
def test_assembled_read_output_maps_repeated_keys_and_publishes_only_when_complete(
    storage, chunk_bytes, pipeline_depth
):
    import msgpack

    from transfer_queue import _rust
    from transfer_queue.rust.client import _decode

    owner = storage[0]
    owner.put_data({"x": torch.arange(24).reshape(6, 4)}, list(range(6)))
    client = Client(owner.server.endpoint, chunk_bytes=chunk_bytes, pipeline_depth=pipeline_depth)
    try:
        plans = [
            client._native.prepare_get(keys, owner.partition, ["x"], chunk_bytes)
            for keys in (["4", "0"], ["1", "4", "5"])
        ]
        with pytest.raises(ValueError, match="permutation"):
            _rust.BatchOutput.from_batches(plans, [[0, 2], [1, 2, 4]])
        output, schema = _rust.BatchOutput.from_batches(plans, [[3, 0], [1, 2, 4]])
        credit = None if client._chunk_budget is None else client._chunk_budget._native
        plans[0].execute_into(output, 0, credit)
        with pytest.raises(RuntimeError, match="incomplete"):
            output.finish()
        plans[1].execute_into(output, 1, credit)
        result = _decode(msgpack.unpackb(schema, raw=False), output.finish(), 5)["x"]
        torch.testing.assert_close(result, torch.arange(24).reshape(6, 4)[[0, 1, 4, 4, 5]])
        result[2].fill_(-1)
        assert result[3, 0].item() == 16
        assert owner.get_data(["x"], [4])["x"][0][0].item() == 16
    finally:
        client.close()


def test_assembled_read_output_rejects_partial_result_after_source_removal(storage):
    from transfer_queue import _rust

    owner = storage[0]
    owner.put_data({"x": torch.arange(8).reshape(2, 4)}, [0, 1])
    client = Client(owner.server.endpoint, pipeline_depth=2)
    try:
        plans = [client._native.prepare_get([key], owner.partition, ["x"], client._chunk_bytes) for key in ["0", "1"]]
        output, _ = _rust.BatchOutput.from_batches(plans, [[0], [1]])
        credit = client._chunk_budget._native
        plans[0].execute_into(output, 0, credit)
        owner.clear([1])
        with pytest.raises((ValueError, RuntimeError), match="does not exist"):
            plans[1].execute_into(output, 1, credit)
        with pytest.raises(RuntimeError, match="incomplete"):
            output.finish()
    finally:
        client.close()


@pytest.mark.asyncio
async def test_native_batch_get_preserves_simple_storage_columns_and_heterogeneous_fallback(storage):
    first, _ = storage
    second = NativeStorageData(
        8, {"transport": "zmq", "_native_endpoint": first.server.endpoint, "_native_partition": "second"}
    )
    transfer = NativePayloadTransfer({"first": first.peer_info, "second": second.peer_info})
    try:
        first.put_data(
            {"x": [torch.tensor([1, 2]), torch.tensor([3])], "s": torch.tensor([4, 5]), "obj": ["one", {"a": 2}]},
            [0, 2],
        )
        second.put_data({"x": [torch.tensor([6, 7, 8])], "s": torch.tensor([9]), "obj": ["two"]}, [1])
        result = await transfer.get_batch(
            [(first.peer_info, [2, 0], [2, 0]), (second.peer_info, [1, 1], [1, 3])], ["x", "s", "obj"]
        )
        assert result["x"].is_nested
        assert [v.tolist() for v in result["x"].unbind()] == [[1, 2], [6, 7, 8], [3], [6, 7, 8]]
        assert result["s"].tolist() == [4, 9, 5, 9]
        assert result.get("obj").tolist() == ["one", "two", {"a": 2}, "two"]
        result["x"][1].fill_(-1)
        assert result["x"][3].tolist() == [6, 7, 8]
        second.put_data({"x": torch.tensor([7])}, [1])
        assert await transfer.get_batch([(first.peer_info, [0], [0]), (second.peer_info, [1], [1])], ["x"]) is None
    finally:
        transfer.shutdown()
        second.close()


@pytest.mark.asyncio
async def test_missing_data_and_callback_failures_have_distinct_error_codes(storage):
    from transfer_queue.storage.payload_transfer import StorageRejected, TransferError

    owner, transfer = storage
    await request(storage, Operation.PUT, [0], {"x": torch.tensor([[7]])})
    for indexes, fields in [([1], ["x"]), ([0], ["absent"])]:
        with pytest.raises(StorageRejected) as missing:
            await request(storage, Operation.GET, indexes, fields=fields)
        assert missing.value.missing_key
        with pytest.raises(StorageRejected) as batch_missing:
            await transfer.get_batch([(owner.peer_info, indexes, [0])], fields)
        assert batch_missing.value.missing_key

    def reject(row):
        raise ValueError("does not exist: application callback detail")

    with pytest.raises(TransferError) as callback:
        await request(storage, Operation.GET, [0], fields=["x"], data_parser=reject)
    assert not isinstance(callback.value, StorageRejected)


@pytest.mark.asyncio
async def test_native_update_uses_catalog_held_flags_and_rolls_back(storage):
    await request(storage, Operation.PUT, [0, 1], {"x": torch.tensor([[10], [20]])})
    plan = {"x": {"dtype": torch.int64, "is_non_tensor": False, "held": [False, True]}}
    reply = await request(
        storage,
        Operation.UPDATE,
        [0, 1],
        {"x": torch.tensor([[1], [2]])},
        merge_fn=lambda old, new: old + new,
        merge_plan=plan,
    )
    assert reply.meta["stored_shapes"]["x"] == {"dtype": torch.int64, "shapes": [[1], [1]]}
    assert [v.item() for v in storage[0].get_data(["x"], [0, 1])["x"]] == [1, 22]

    def fail_on_second(old, new):
        if old.item() == 22:
            raise ValueError("merge rejected")
        return old + new

    plan["x"]["held"] = [True, True]
    with pytest.raises(TransferError, match="merge rejected"):
        await request(
            storage, Operation.UPDATE, [0, 1], {"x": torch.tensor([[1], [2]])}, merge_fn=fail_on_second, merge_plan=plan
        )
    assert [v.item() for v in storage[0].get_data(["x"], [0, 1])["x"]] == [1, 22]


def test_native_checkpoint_replaces_only_after_validation(storage, tmp_path):
    data = storage[0]
    data.put_data({"x": torch.tensor([[1]])}, [0])
    path = tmp_path / "storage"
    data.save_checkpoint(path, "unit")
    data.put_data({"x": torch.tensor([[2]])}, [0])
    corrupt = tmp_path / "corrupt"
    corrupt.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError):
        data.load_checkpoint(corrupt)
    assert data.get_data(["x"], [0])["x"][0].item() == 2
    assert data.load_checkpoint(path) == 8
    assert data.get_data(["x"], [0])["x"][0].item() == 1


@pytest.mark.asyncio
async def test_native_metrics_include_parser_failures(storage):
    await request(storage, Operation.PUT, [0], {"x": torch.tensor([[1]])})

    def parser(columns, args):
        raise ValueError("rejected parser input")

    with pytest.raises(TransferError, match="rejected parser input"):
        await request(storage, Operation.GET, [0], fields=["x"], data_parser=parser)
    stats = storage[0].request_stats()
    assert stats["PUT_DATA"]["count"] == 1
    assert stats["GET_DATA"]["count"] == 1
    assert stats["GET_DATA"]["errors"] == 1
    assert sum(stats["GET_DATA"]["buckets"]) == 1


@pytest.mark.asyncio
async def test_native_parser_uses_returned_data_and_preserves_mixed_values(storage):
    await request(
        storage,
        Operation.PUT,
        [0, 1],
        {"x": torch.tensor([[1], [2]])},
        data_parser=lambda columns: {"x": columns["x"] * 3},
    )
    assert [row.item() for row in storage[0].get_data(["x"], [0, 1])["x"]] == [3, 6]
    parsed = await request(
        storage,
        Operation.GET,
        [0, 1],
        fields=["x"],
        data_parser=lambda columns, args: {"x": [columns["x"][0], "mixed"]},
    )
    assert parsed.payload["x"][0].item() == 3
    assert parsed.payload["x"][1] == "mixed"
    with pytest.raises(TransferError, match="must return a dict"):
        await request(storage, Operation.PUT, [0], {"x": torch.tensor([[9]])}, data_parser=lambda columns: None)
    assert storage[0].get_data(["x"], [0])["x"][0].item() == 3


def test_shared_service_keeps_capacity_checkpoint_and_metrics_per_unit(storage, tmp_path):
    first = storage[0]
    second = NativeStorageData(
        1,
        {
            "_native_endpoint": first.server.endpoint,
            "_native_partition": "second",
            "transport": "zmq",
        },
    )
    transfer = NativePayloadTransfer({"first": first.peer_info, "second": second.peer_info})
    try:
        assert len(transfer._clients) == 1
        first.put_data({"x": torch.tensor([[1]])}, [0])
        second.put_data({"x": torch.tensor([[2]])}, [0])
        with pytest.raises(RuntimeError, match="capacity"):
            second.put_data({"x": torch.tensor([[3]])}, [1])
        first.put_data({"x": torch.tensor([[3]])}, [1])
        path = tmp_path / "unit"
        first.save_checkpoint(path, "first")
        first.clear([0, 1])
        first.load_checkpoint(path)
        assert first.active_key_count == 2
        assert second.active_key_count == 1
        assert second.get_data(["x"], [0])["x"][0].item() == 2
        assert first.request_stats()["PUT_DATA"]["errors"] == 0
        assert second.request_stats()["PUT_DATA"]["errors"] == 1
    finally:
        transfer.shutdown()
        second.close()


@pytest.mark.parametrize(
    "transport",
    [
        "zmq",
        pytest.param("ucx", marks=pytest.mark.skipif(os.environ.get("TQ_TEST_UCX") != "1", reason="requires RDMA")),
    ],
)
def test_native_service_supports_admin_writer_and_reader(transport):
    owner = NativeStorageData(8, {"transport": transport})
    clients = []
    try:
        # Keep both client pools open alongside the owner's administrative connection.
        for _ in range(2):
            clients.append(Client(owner.server.endpoint, backend=transport, concurrency=8, connection_mode="ready"))
        writer, reader = clients
        assert reader.startup_metrics["direct_rma"] == (transport == "ucx")
        batch = TensorDict({"x": torch.arange(6).reshape(2, 3)}, batch_size=[2])
        writer.kv_batch_put(["0", "1"], owner.partition, batch)
        read = reader._native.prepare_get(["1", "0"], owner.partition, ["x"], reader._chunk_bytes)
        assert read.has_column_groups() == (transport == "ucx")
        del read
        assert torch.equal(reader.kv_batch_get(["1", "0"], owner.partition)["x"], batch["x"].flip(0))
        from transfer_queue import _rust

        reads = [reader._native.prepare_get([key], owner.partition, ["x"], reader._chunk_bytes) for key in ["1", "0"]]
        output, _ = _rust.BatchOutput.from_batches(reads, [[1], [0]])
        for index, read in enumerate(reads):
            read.execute_into(output, index, None if reader._chunk_budget is None else reader._chunk_budget._native)
        restored = torch.from_numpy(output.finish()[0]).view(torch.int64).reshape(2, 3)
        torch.testing.assert_close(restored, batch["x"])
        assert owner.active_key_count == 2
        owner.clear([0, 1])
        assert reader.kv_list(owner.partition) == {owner.partition: {}}
    finally:
        for client in clients:
            client.close()
        owner.close()


@pytest.mark.parametrize(
    "transport",
    [
        "zmq",
        pytest.param("ucx", marks=pytest.mark.skipif(os.environ.get("TQ_TEST_UCX") != "1", reason="requires RDMA")),
    ],
)
@pytest.mark.parametrize("units", [1, 3, 8, 16])
@pytest.mark.asyncio
async def test_native_merged_partitions_preserve_repeated_ragged_rows_and_output_ownership(units, transport):
    first = NativeStorageData(4, {"transport": transport})
    stores = [first]
    transfer = None
    try:
        for index in range(1, units):
            stores.append(
                NativeStorageData(
                    4,
                    {
                        "transport": transport,
                        "_native_endpoint": first.server.endpoint,
                        "_native_partition": f"partition-{index}",
                        "_native_client": first.client,
                    },
                )
            )
        for index, store in enumerate(stores):
            store.put_data(
                {
                    "dense": torch.arange(8).reshape(2, 4) + index * 100,
                    "ragged": [torch.arange(1), torch.arange(3) + index],
                    "empty": torch.empty((2, 0)),
                    "label": [f"{index}-a", f"{index}-b"],
                },
                [0, 1],
            )
        transfer = NativePayloadTransfer({str(i): store.peer_info for i, store in enumerate(stores)})
        count = units * 3
        positions = list(reversed(range(count)))
        requests = [(store.peer_info, [1, 0, 1], positions[3 * i : 3 * i + 3]) for i, store in enumerate(stores)]
        actual = await transfer.get_batch(requests, ["label", "dense", "empty", "ragged"])
        assert actual is not None
        for index, (_, keys, rows) in enumerate(requests):
            for key, row in zip(keys, rows, strict=True):
                torch.testing.assert_close(actual["dense"][row], torch.arange(4) + key * 4 + index * 100)
                expected = torch.arange(1) if key == 0 else torch.arange(3) + index
                torch.testing.assert_close(actual["ragged"][row], expected)
                assert actual["empty"][row].numel() == 0
                assert actual["label"][row] == f"{index}-{'a' if key == 0 else 'b'}"
        original = actual["dense"][positions[2]].clone()
        actual["dense"][positions[0]].fill_(-1)
        torch.testing.assert_close(actual["dense"][positions[2]], original)
        torch.testing.assert_close(first.get_data(["dense"], [1])["dense"][0], torch.arange(4) + 4)
        for store in stores:
            store.clear([0, 1])
        torch.testing.assert_close(actual["dense"][positions[2]], original)
    finally:
        if transfer is not None:
            transfer.shutdown()
        for store in reversed(stores):
            store.close()


@pytest.mark.skipif(os.environ.get("TQ_TEST_UCX") != "1", reason="requires RDMA")
@pytest.mark.asyncio
async def test_native_merged_partitions_preserve_ownership_during_cancellation(monkeypatch):
    import asyncio
    import threading

    from transfer_queue.rust import storage as native_storage

    owner = NativeStorageData(4, {"transport": "ucx"})
    transfer = NativePayloadTransfer({"unit": owner.peer_info})
    entered, release = threading.Event(), threading.Event()
    decode = native_storage._decode_fields

    def blocked_decode(*args):
        entered.set()
        assert release.wait(10), "decoder was not released"
        return decode(*args)

    task = None
    try:
        owner.put_data({"x": torch.arange(8).reshape(2, 4), "label": ["one", "two"]}, [0, 1])
        monkeypatch.setattr(native_storage, "_decode_fields", blocked_decode)
        task = asyncio.create_task(transfer.get_batch([(owner.peer_info, [1, 0], [0, 1])], ["x", "label"]))
        assert await asyncio.to_thread(entered.wait, 10), "decoder did not start"
        for _ in range(2):
            task.cancel()
            await asyncio.sleep(0.01)
            assert not task.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        client = transfer._clients[owner.server.endpoint]
        assert client._chunk_budget._native.usage() == (0, 0)
        assert owner.client._storage_stats()[0]["active_read_snapshots"] == 0
    finally:
        release.set()
        if task is not None:
            await asyncio.gather(task, return_exceptions=True)
        transfer.shutdown()
        owner.close()


@pytest.mark.skipif(os.environ.get("TQ_TEST_UCX") != "1", reason="requires RDMA")
@pytest.mark.parametrize("decode_error", [False, True])
def test_merged_snapshot_windows_keep_old_values_after_sources_are_replaced(monkeypatch, decode_error):
    import msgpack

    from transfer_queue import _rust
    from transfer_queue.rust.client import _decode_fields

    monkeypatch.setenv("TQ_UCX_READ_BYTES", str(1024**2))
    first = NativeStorageData(64, {"transport": "ucx"})
    stores = [first]
    client = None
    try:
        for index in range(1, 3):
            stores.append(
                NativeStorageData(
                    64,
                    {
                        "transport": "ucx",
                        "_native_endpoint": first.server.endpoint,
                        "_native_partition": f"snapshot-{index}",
                        "_native_client": first.client,
                    },
                )
            )
        values = [torch.arange(32 * 4096).reshape(32, 4096) + i * 1_000_000 for i in range(3)]
        labels = {
            "z_label": [f"row-{row}" for row in range(32)],
            "z_note": [f"数据-{row}" * (row + 1) for row in range(32)],
            "z_empty": [""] * 32,
        }
        for store, value in zip(stores, values, strict=True):
            store.put_data({"x": value, **labels}, list(range(32)))
        client = Client(
            first.server.endpoint,
            backend="ucx",
            concurrency=2,
            chunk_bytes=256 * 1024,
            pipeline_depth=1,
            inflight_bytes=512 * 1024,
        )
        layout, _ = client._call("layout", first.partition, ["0"], select_fields=["z_label", "x"])
        assert [field["name"] for field in layout["fields"]] == ["x", "z_label"]
        rows = list(range(32)) + [7]
        plans = [
            client._native.prepare_get([str(i) for i in rows], store.partition, [*labels, "x"], client._chunk_bytes)
            for store in stores
        ]
        output = _rust.ReadBatch.from_batches(plans, [[row * 3 + unit for row in range(33)] for unit in range(3)])
        # A completed group must release credit before the next can start.
        assert len(output.plans()) > client._chunk_budget.slots
        del plans  # The merged plan must retain every snapshot itself.
        with pytest.raises(RuntimeError, match="incomplete"):
            output.finish()
        for store, value in zip(stores, values, strict=True):
            store.put_data({"x": value + 17}, list(range(32)))
            store.clear(list(range(32)))

        def decode_group(schema, payload):
            fields = _decode_fields(msgpack.unpackb(schema, raw=False), payload, 99, client._native)
            if decode_error:
                raise ValueError(f"decode {next(iter(fields))}")
            return fields

        if decode_error:
            # Objects are scheduled first, but errors retain original field order.
            with pytest.raises(ValueError, match="decode x"):
                output.execute_decoded(client._chunk_budget._native, decode_group)
        else:
            groups = output.execute_decoded(client._chunk_budget._native, decode_group)
            fields = {name: value for group in groups for name, value in group.items()}
            actual = fields["x"]
            torch.testing.assert_close(actual, torch.stack([values[unit][row] for row in rows for unit in range(3)]))
            for name, column in labels.items():
                assert fields[name].tolist() == [column[row] for row in rows for _ in range(3)]
            actual[7 * 3].fill_(-1)
            torch.testing.assert_close(actual[32 * 3], values[0][7])
        assert client._chunk_budget._native.usage() == (0, 0)
        assert first.client._storage_stats()[0]["active_read_snapshots"] == 0
    finally:
        if client is not None:
            client.close()
        for store in reversed(stores):
            store.close()


@pytest.mark.parametrize(
    "transport",
    [
        "zmq",
        pytest.param("ucx", marks=pytest.mark.skipif(os.environ.get("TQ_TEST_UCX") != "1", reason="requires RDMA")),
    ],
)
def test_decoded_string_columns_keep_row_metadata_independent(transport):
    import pickle

    from tensordict import NonTensorData, NonTensorStack

    values = ["", "a\0b", "é数据🌍", "x" * 9001, "tail"]
    order = [3, 0, 4, 1, 2, 3]
    expected = [values[index] for index in order]
    owner = NativeStorageData(8, {"transport": transport})
    client = Client(owner.server.endpoint, backend=transport, concurrency=1)
    try:
        client._put_columns(
            [str(i) for i in range(len(values))],
            owner.partition,
            {"label": values, "note": list(reversed(values)), "index": torch.arange(len(values))},
        )
        actual = client.kv_batch_get([str(i) for i in order], owner.partition)
        assert actual.get("note").tolist() == [values[-1 - index] for index in order]
        torch.testing.assert_close(actual.get("index"), torch.tensor(order))
        column = actual.get("label")
        assert type(column) is NonTensorStack
        assert column.batch_size == torch.Size([len(order)])
        assert column.tolist() == expected
        assert actual[torch.tensor([5, 0, 2])].get("label").tolist() == [expected[i] for i in [5, 0, 2]]
        assert pickle.loads(pickle.dumps(actual)).get("label").tolist() == expected
        clone = column.clone()
        column.set_at_("data", "updated", 0)
        assert column.tolist() == ["updated", *expected[1:]]
        assert clone.tolist() == expected
        assert client.kv_batch_get(["3"], owner.partition).get("label").tolist() == [values[3]]
    finally:
        client.close()
        owner.close()
    assert column.tolist() == ["updated", *expected[1:]]
    rows = column.unbind(0)
    assert all(type(row) is NonTensorData for row in rows)
    rows[0].batch_size = [2]
    assert all(row.batch_size == torch.Size([]) for row in rows[1:])
