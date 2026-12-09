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


@pytest.mark.parametrize("workers", [1, 3])
def test_pooled_string_materialization_owns_ragged_ascii_and_unicode(workers):
    import msgpack
    import numpy as np

    from transfer_queue.rust.client import Client

    server = native.Server("zmq", "tcp://127.0.0.1:*")
    client = Client(server.endpoint, copy_concurrency=workers)
    rows = ["x" * (8192 + index % 137) for index in range(1105)]
    rows += ["", "a\0b", "é" * 9000, "数据" * 5000, "🌍" * 2500]
    frames = [msgpack.packb(row, use_bin_type=True) for row in rows]
    encoded = np.frombuffer(b"".join(frames), dtype="u1").copy()
    try:
        actual = client._native.decode_strings(encoded, list(map(len, frames)))
        assert actual == rows
        encoded.fill(0)
        assert actual == rows
        assert all(type(row) is str for row in actual)
    finally:
        client.close()
        server.close()
    assert actual == rows


def test_pooled_string_materialization_preserves_first_error_and_drains_workers():
    import msgpack
    import numpy as np

    from transfer_queue.rust.client import Client

    server = native.Server("zmq", "tcp://127.0.0.1:*")
    client = Client(server.endpoint, copy_concurrency=3)
    valid = [msgpack.packb("x" * 65537, use_bin_type=True) for _ in range(8)]
    malformed = [valid[0], b"\xa1\xff", *valid[1:], b"\xa2\xc3("]
    try:
        encoded = np.frombuffer(b"".join(malformed), dtype="u1")
        with pytest.raises(UnicodeDecodeError) as error:
            client._native.decode_strings(encoded, list(map(len, malformed)))
        assert error.value.object == b"\xff"
        assert (error.value.start, error.value.end) == (0, 1)
        encoded = np.frombuffer(b"".join(valid), dtype="u1")
        assert client._native.decode_strings(encoded, list(map(len, valid))) == ["x" * 65537] * 8
    finally:
        client.close()
        server.close()
