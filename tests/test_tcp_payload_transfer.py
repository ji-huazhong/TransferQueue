import asyncio
import socket
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest
import torch

from transfer_queue.storage.payload_transfer.base import Operation, PayloadReply, RequestHeader
from transfer_queue.storage.payload_transfer.errors import StorageRejected, TransferError

pytest.importorskip("transfer_queue._native_io")

from transfer_queue.storage.payload_transfer.tcp import (
    TcpPayloadTransfer,
    dense_columns,
    receive_columns,
    send_header,
    transfer_vectors,
)
from transfer_queue.storage.payload_transfer.zmq import ZmqPayloadTransfer
from transfer_queue.utils.enum_utils import Role
from transfer_queue.utils.zmq_utils import ZMQServerInfo


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.complex64, torch.bool])
def test_dense_codec_writes_only_strided_destination_rows(dtype):
    source = torch.arange(51 * 7).reshape(51, 7).to(dtype)
    auxiliary = torch.arange(51 * 3).reshape(51, 3)
    target = torch.full_like(source, True if dtype == torch.bool else -3)
    auxiliary_target = torch.full_like(auxiliary, -9)
    untouched = target.clone()
    view = target[1::3]
    auxiliary_view = auxiliary_target[1::3]
    descriptors, buffers = dense_columns({"field": source[1::3], "auxiliary": auxiliary[1::3]})
    sender, receiver = socket.socketpair()
    with sender, receiver, ThreadPoolExecutor(1) as executor:
        sending = executor.submit(transfer_vectors, sender, buffers)
        result = receive_columns(receiver, descriptors, {"field": view, "auxiliary": auxiliary_view})
        sending.result(timeout=3)
    assert result["field"] is view
    assert torch.equal(view, source[1::3])
    assert torch.equal(target[::3], untouched[::3])
    assert torch.equal(target[2::3], untouched[2::3])
    assert result["auxiliary"] is auxiliary_view
    assert torch.equal(auxiliary_view, auxiliary[1::3])
    assert torch.all(auxiliary_target[::3] == -9)
    assert torch.all(auxiliary_target[2::3] == -9)


def test_actual_schema_mismatch_allocates_without_touching_destination():
    source = torch.arange(35).reshape(5, 7)
    target = torch.full((5, 8), -9)
    descriptors, buffers = dense_columns({"x": source})
    sender, receiver = socket.socketpair()
    with sender, receiver, ThreadPoolExecutor(1) as executor:
        sending = executor.submit(transfer_vectors, sender, buffers)
        result = receive_columns(receiver, descriptors, {"x": target})
        sending.result(timeout=3)
    assert torch.equal(result["x"], source)
    assert torch.all(target == -9)


def test_uniform_nested_put_uses_existing_codec():
    nested = torch.nested.as_nested_tensor([torch.ones(2, 3), torch.ones(2, 3)], layout=torch.jagged)
    assert dense_columns({"x": nested}) is None


@pytest.mark.asyncio
async def test_commit_then_roundtrip_into_output_and_reuse_connection():
    stored = {}

    def handle(header, payload):
        if header.operation == Operation.PUT:
            stored.update(payload)
            return PayloadReply()
        if header.params.get("reject"):
            raise StorageRejected("missing", missing_key=True)
        return PayloadReply(payload={key: list(value) for key, value in stored.items()})

    server = TcpPayloadTransfer(owner_id="server")
    client = TcpPayloadTransfer(owner_id="client")
    peer = server.listen(handle=handle, address=ZMQServerInfo(Role.STORAGE, "server", "127.0.0.1", {}))
    source = torch.arange(21 * 11).reshape(21, 11).float()[::3]
    output = torch.full((21, 11), -1.0)
    destination = output[::3]
    try:
        put_reply = await client.request(peer, RequestHeader(Operation.PUT), send={"x": source})
        assert put_reply.wire_bytes > source.numel() * source.element_size()
        assert torch.equal(stored["x"], source)
        response = await client.request_into(peer, RequestHeader(Operation.GET), destinations={"x": destination})
        assert response.wire_bytes > source.numel() * source.element_size()
        assert response.payload["x"] is destination
        assert torch.equal(destination, source)
        assert torch.all(output[1::3] == -1)
        assert len(client._connections) == 1
        with pytest.raises(StorageRejected, match="missing"):
            await client.request(peer, RequestHeader(Operation.GET, {"reject": True}))
        await client.request(peer, RequestHeader(Operation.GET))
        assert len(client._connections) == 1
        source.zero_()
        assert torch.any(stored["x"] != 0)
    finally:
        client.shutdown()
        server.shutdown()


@pytest.mark.asyncio
async def test_cancel_closes_transfer_before_returning_and_allows_next_request():
    entered, release = Event(), Event()

    def handle(header, payload):
        if header.params.get("block"):
            entered.set()
            assert release.wait(5)
        return PayloadReply(payload={"x": torch.ones(2, 3)})

    server = TcpPayloadTransfer(owner_id="server")
    client = TcpPayloadTransfer(owner_id="client")
    peer = server.listen(handle=handle, address=ZMQServerInfo(Role.STORAGE, "server", "127.0.0.1", {}))
    target = torch.zeros(2, 3)
    try:
        request = asyncio.create_task(
            client.request_into(peer, RequestHeader(Operation.GET, {"block": True}), destinations={"x": target})
        )
        assert await asyncio.to_thread(entered.wait, 3)
        request.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(request, 3)
        assert not client._connections
        assert torch.all(target == 0)
        release.set()
        response = await client.request(peer, RequestHeader(Operation.GET))
        assert torch.all(response.payload["x"] == 1)
    finally:
        release.set()
        client.shutdown()
        server.shutdown()


@pytest.mark.asyncio
async def test_fallback_preserves_parser_and_nontensor_requests(monkeypatch):
    calls = []

    async def fallback(self, peer, header, *, send=None):
        calls.append((peer.backend, header, send))
        return PayloadReply(payload={"x": ["hello"]})

    monkeypatch.setattr(ZmqPayloadTransfer, "request", fallback)
    server = TcpPayloadTransfer(owner_id="server")
    client = TcpPayloadTransfer(owner_id="client")
    peer = server.listen(
        handle=lambda *_: PayloadReply(payload={"x": ["hello"]}),
        address=ZMQServerInfo(Role.STORAGE, "server", "127.0.0.1", {}),
    )
    try:
        await client.request(peer, RequestHeader(Operation.PUT), send={"x": ["hello"]})
        await client.request(peer, RequestHeader(Operation.GET, {"data_parser": lambda x: x}))
        result = await client.request(peer, RequestHeader(Operation.GET))
        assert result.payload["x"] == ["hello"]
        assert len(calls) == 3
        assert all(backend == "zmq" for backend, _, _ in calls)
    finally:
        client.shutdown()
        server.shutdown()


@pytest.mark.asyncio
async def test_shutdown_rejects_new_work():
    client = TcpPayloadTransfer(owner_id="client")
    client.shutdown()
    with pytest.raises(TransferError, match="unavailable"):
        await client.request(None, RequestHeader(Operation.GET))


def test_partial_put_never_reaches_storage_handler():
    calls = []
    server = TcpPayloadTransfer(owner_id="server")
    peer = server.listen(
        handle=lambda *args: calls.append(args), address=ZMQServerInfo(Role.STORAGE, "server", "127.0.0.1", {})
    )
    try:
        with socket.create_connection(peer.address["tcp"], timeout=3) as sender:
            descriptors, _ = dense_columns({"x": torch.ones(1024)})
            send_header(sender, {"header": RequestHeader(Operation.PUT), "columns": descriptors})
            sender.sendall(b"partial")
    finally:
        server.shutdown()
    assert calls == []
