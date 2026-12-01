from contextlib import ExitStack

import pytest
import torch
from tensordict import TensorDict

import transfer_queue.storage.managers.simple_storage_manager as storage
from transfer_queue.controller import TransferQueueController
from transfer_queue.metadata import extract_field_schema
from transfer_queue.storage.simple_storage import SimpleStorageUnit

pytest.importorskip("transfer_queue._native_io")


@pytest.mark.asyncio
async def test_modulo_get_uses_final_output_without_copy(monkeypatch):
    payload_config = {"backend": "tcp", "max_inflight_per_peer": 4, "chunk_bytes": 256}
    monkeypatch.setattr("transfer_queue.controller.get_node_ip_address", lambda: "127.0.0.1")
    monkeypatch.setattr("transfer_queue.storage.simple_storage.get_node_ip_address", lambda: "127.0.0.1")
    monkeypatch.setattr(storage, "_PUT_SPLIT_MIN_BYTES", 0)
    with ExitStack() as cleanup:
        controller = TransferQueueController.__ray_metadata__.modified_class()
        cleanup.callback(controller.shutdown)
        units = [
            SimpleStorageUnit.__ray_metadata__.modified_class({"payload_transfer": payload_config}) for _ in range(4)
        ]
        for unit in units:
            cleanup.callback(unit.shutdown)
        manager = storage.AsyncSimpleStorageManager(
            controller.get_zmq_server_info(),
            {
                "payload_transfer": payload_config,
                "zmq_info": {unit.storage_unit_id: unit.get_zmq_server_info() for unit in units},
                "payload_peers": {unit.storage_unit_id: unit.get_payload_peer_info() for unit in units},
            },
        )
        cleanup.callback(manager.close)
        expected = torch.arange(65 * 17).reshape(65, 17).float()
        data = TensorDict({"x": expected}, batch_size=65)
        metadata = controller.get_metadata(["x"], "test", mode="insert", batch_size=65)
        await manager.put_data(data, metadata)
        metadata.field_schema = extract_field_schema(data)

        def forbid_copy(*args):
            pytest.fail("Dense direct GET attempted an intermediate payload copy")

        monkeypatch.setattr(manager, "_copy_received_columns", forbid_copy)
        result = await manager.get_data(metadata)
        assert torch.equal(result["x"].values().reshape_as(expected), expected)
        assert len(manager.payload_transfer._connections) <= 16
        await manager.clear_data(metadata)
