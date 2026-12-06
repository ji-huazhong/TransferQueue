# SPDX-License-Identifier: Apache-2.0
"""Both native planes are built and loaded from the same extension."""

import pytest
import torch
from tensordict import TensorDict

native = pytest.importorskip("transfer_queue._rust")


def test_native_storage_and_catalog_share_extension():
    from transfer_queue.rust.client import Client

    catalog = native.ControllerEngine("127.0.0.1", "native-test")
    server = native.Server("zmq", "tcp://127.0.0.1:*")
    client = Client(server.endpoint)
    try:
        assert catalog.list_partitions() == []
        data = TensorDict({"value": torch.arange(6).reshape(2, 3)}, batch_size=[2])
        client.kv_batch_put(["a", "b"], "p", data)
        result = client.kv_batch_get(["b", "a"], "p")
        assert torch.equal(result["value"], data["value"].flip(0))
        client.kv_clear(["a", "b"], "p")
        assert client.kv_exists(["a", "b"], "p") == {}
        assert catalog.list_partitions() == []
    finally:
        client.close()
        server.close()
        catalog.close()
