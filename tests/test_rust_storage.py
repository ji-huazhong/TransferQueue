# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from transfer_queue.storage.payload_transfer import Operation, RequestHeader, TransferError

pytest.importorskip("transfer_queue._rust")

from transfer_queue.rust.storage import NativePayloadTransfer, NativeStorageData


@pytest.fixture
def storage():
    data = NativeStorageData(8, {"transport": "zmq"})
    transfer = NativePayloadTransfer({"unit": data.peer_info})
    yield data, transfer
    transfer.shutdown()
    data.close()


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

    def parser(columns):
        raise ValueError("parser failed")

    with pytest.raises(TransferError, match="parser failed"):
        await request(storage, Operation.GET, [0], fields=["x"], data_parser=parser)
    stats = storage[0].request_stats()
    assert stats["PUT_DATA"]["count"] == 1
    assert stats["GET_DATA"]["count"] == 1
    assert stats["GET_DATA"]["errors"] == 1
    assert sum(stats["GET_DATA"]["buckets"]) == 1
