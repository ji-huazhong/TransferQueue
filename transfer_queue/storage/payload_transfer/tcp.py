"""Persistent Rust TCP scatter/gather with ZMQ for unsupported payloads."""

import asyncio
import os
import socket
import struct
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from math import prod
from threading import Event, Lock, Thread

import cloudpickle
import torch

from transfer_queue._native_io import transfer as native_transfer
from transfer_queue.utils.tensor_utils import coalesce_tensor_rows

from .base import Operation, PayloadPeerInfo, PayloadReply
from .errors import StorageRejected, TransferError, TransferTimeout
from .zmq import ZmqPayloadTransfer


def transfer_vectors(connection, buffers, *, receive=False, receive_lowat=0):
    views = [memoryview(value) for value in buffers]
    return native_transfer(
        connection.fileno(),
        views,
        receive=receive,
        timeout=connection.gettimeout() or 200.0,
        receive_lowat=receive_lowat,
    )[0]


def tensor_vectors(value):
    if value.is_contiguous():
        return [value.detach().reshape(-1).view(torch.uint8).numpy()]
    rows = value.detach().as_strided((len(value), value[0].numel()), (value.stride(0), 1))
    byte_rows = rows.view(torch.uint8).numpy()
    # Broadcast or overlapping source rows retain the existing per-row representation.
    return [byte_rows] if byte_rows.strides[0] >= byte_rows.shape[1] else list(byte_rows)


def dense_columns(payload):
    """Describe CPU rows without requiring adjacent rows to share storage."""
    descriptors, buffers = {}, []
    for field, value in payload.items():
        value = coalesce_tensor_rows(value)
        if isinstance(value, torch.Tensor):
            if value.ndim == 0 or value.is_nested or value.is_quantized or value.layout != torch.strided:
                return None
            rows = value
        elif isinstance(value, list) and value:
            rows = value
        else:
            return None
        if not len(rows):
            return None
        first = rows[0]
        if not isinstance(first, torch.Tensor):
            return None
        # Tensor rows share dtype, shape, device and inner strides; one row proves the layout.
        check_rows = (first,) if isinstance(value, torch.Tensor) else rows
        if any(
            not isinstance(row, torch.Tensor)
            or row.is_nested
            or row.is_quantized
            or row.layout != torch.strided
            or row.device.type != "cpu"
            or not row.is_contiguous()
            or row.is_conj()
            or row.is_neg()
            or row.shape != first.shape
            or row.dtype != first.dtype
            for row in check_rows
        ):
            return None
        shape = (len(rows), *first.shape)
        descriptors[field] = dict(
            shape=shape, dtype=str(first.dtype).removeprefix("torch."), bytes=prod(shape) * first.element_size()
        )
        if isinstance(value, torch.Tensor):
            buffers.extend(tensor_vectors(value))
        else:
            for row in rows:
                buffers.extend(tensor_vectors(row))
    return descriptors, buffers


def send_header(connection, header):
    body = cloudpickle.dumps(header)
    transfer_vectors(connection, [struct.pack("!Q", len(body)), body])
    return len(body) + 8


def receive_header(connection):
    size = bytearray(8)
    transfer_vectors(connection, [size], receive=True)
    body = bytearray(struct.unpack("!Q", size)[0])
    transfer_vectors(connection, [body], receive=True)
    return cloudpickle.loads(body), len(body) + 8


def receive_columns(connection, descriptors, destinations=None, *, receive_lowat=0):
    columns, buffers = {}, []
    for field, descriptor in descriptors.items():
        shape = tuple(descriptor["shape"])
        dtype = getattr(torch, descriptor["dtype"], None)
        if (
            not isinstance(dtype, torch.dtype)
            or not shape
            or any(not isinstance(size, int) or size < 0 for size in shape)
            or descriptor["bytes"] != prod(shape) * dtype.itemsize
        ):
            raise TransferError("Invalid dense tensor descriptor")
        target = (destinations or {}).get(field)
        if (
            not isinstance(target, torch.Tensor)
            or target.is_nested
            or target.layout != torch.strided
            or target.device.type != "cpu"
            or tuple(target.shape) != shape
            or target.dtype != dtype
            or target.is_conj()
            or target.is_neg()
            or (len(target) and not target[0].is_contiguous())
        ):
            target = torch.empty(shape, dtype=dtype)
        buffers.extend(tensor_vectors(target))
        columns[field] = target
    transfer_vectors(connection, buffers, receive=True, receive_lowat=receive_lowat)
    return columns


def close_socket(connection):
    if connection is None:
        return
    try:
        connection.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass
    connection.close()


class TcpPayloadTransfer(ZmqPayloadTransfer):
    """Keep payload bytes out of intermediate contiguous client buffers."""

    def __init__(self, *, owner_id, pool=None, max_inflight_per_peer=4, io_workers=64, receive_lowat=0):
        self._max_inflight = int(max_inflight_per_peer)
        workers = int(io_workers)
        self._receive_lowat = int(receive_lowat)
        if self._max_inflight < 1 or workers < 1:
            raise ValueError("TCP concurrency and worker counts must be positive")
        if not 0 <= self._receive_lowat <= 2**31 - 1:
            raise ValueError("TCP receive_lowat must be nonnegative and fit a C int")
        super().__init__(owner_id=owner_id, pool=pool)
        self._connections_lock = Lock()
        self._connections = set()
        self._idle = defaultdict(list)
        self._gates = {}
        self._threads = []
        self._listener = None
        self._executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="tq-tcp")
        self._timeout = float(os.environ.get("TQ_SIMPLE_STORAGE_SEND_RECV_TIMEOUT", "200"))

    def listen(self, *, handle, address=None):
        fallback = super().listen(handle=handle, address=address)
        listener = socket.socket(socket.AF_INET6 if ":" in address.ip else socket.AF_INET)
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind((address.ip, 0))
        listener.listen(128)
        listener.settimeout(0.2)
        self._listener = listener
        thread = Thread(target=self._accept, daemon=True, name="tq-tcp-listen")
        self._threads.append(thread)
        thread.start()
        return PayloadPeerInfo("tcp", {"tcp": listener.getsockname()[:2], "zmq": fallback})

    def _accept(self):
        while not self._closed.is_set():
            try:
                connection, _ = self._listener.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            connection.settimeout(self._timeout)
            connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            with self._connections_lock:
                if self._closed.is_set():
                    close_socket(connection)
                    return
                self._connections.add(connection)
                thread = Thread(target=self._serve, args=(connection,), daemon=True, name="tq-tcp-serve")
                self._threads.append(thread)
                thread.start()

    def _serve(self, connection):
        try:
            while not self._closed.is_set():
                request, _ = receive_header(connection)
                header = request["header"]
                data = (
                    receive_columns(connection, request["columns"], receive_lowat=self._receive_lowat)
                    if header.operation == Operation.PUT
                    else None
                )
                try:
                    with self._handler_lock:
                        if self._closed.is_set():
                            return
                        reply = self._handle(header, data)
                    encoded = dense_columns(reply.payload) if reply.payload is not None else ({}, [])
                    if encoded is None:
                        send_header(connection, {"fallback": True})
                    else:
                        descriptors, buffers = encoded
                        send_header(connection, {"meta": reply.meta, "columns": descriptors})
                        transfer_vectors(connection, buffers)
                except StorageRejected as exc:
                    send_header(connection, {"error": str(exc), "missing_key": exc.missing_key})
        except (OSError, EOFError, TransferError):
            pass
        finally:
            close_socket(connection)
            with self._connections_lock:
                self._connections.discard(connection)

    async def request(self, peer_info, header, *, send=None):
        return await self.request_into(peer_info, header, send=send)

    async def request_into(self, peer_info, header, *, send=None, destinations=None):
        if self._closed.is_set():
            raise TransferError("Payload client is unavailable")
        if not isinstance(peer_info, PayloadPeerInfo):
            raise TransferError("Invalid payload peer")
        if peer_info.backend == "zmq":
            return await super().request(peer_info, header, send=send)
        if peer_info.backend != "tcp":
            raise TransferError("Invalid TCP peer")
        if header.operation == Operation.GET and send is not None:
            raise ValueError("GET does not accept send field data")
        if header.operation != Operation.GET and send is None:
            raise ValueError("Write requires send field data")
        eligible = header.operation in (Operation.PUT, Operation.GET) and header.params.get("data_parser") is None
        if not eligible:
            return await super().request(peer_info.address["zmq"], header, send=send)
        peer = tuple(peer_info.address["tcp"])
        gate = self._gates.setdefault(peer, asyncio.Semaphore(self._max_inflight))
        cancelled = Event()
        holder = []

        def exchange():
            encoded = dense_columns(send) if send is not None else ({}, [])
            if encoded is None:
                return None
            descriptors, buffers = encoded
            with self._connections_lock:
                if self._closed.is_set() or cancelled.is_set():
                    raise TransferError("Payload request was closed")
                connection = self._idle[peer].pop() if self._idle[peer] else None
            reusable = False
            try:
                if connection is None:
                    connection = socket.socket(socket.AF_INET6 if ":" in peer[0] else socket.AF_INET)
                    connection.settimeout(self._timeout)
                    connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    connecting = True
                else:
                    connecting = False
                with self._connections_lock:
                    if self._closed.is_set() or cancelled.is_set():
                        raise TransferError("Payload request was closed")
                    self._connections.add(connection)
                    holder.append(connection)
                if connecting:
                    connection.connect(peer)
                request_header_bytes = send_header(connection, {"header": header, "columns": descriptors})
                transfer_vectors(connection, buffers)
                result, reply_header_bytes = receive_header(connection)
                if "error" in result:
                    reusable = True
                    raise StorageRejected(result["error"], missing_key=result["missing_key"])
                if result.get("fallback"):
                    reusable = True
                    return None
                payload = (
                    receive_columns(connection, result["columns"], destinations, receive_lowat=self._receive_lowat)
                    if header.operation == Operation.GET
                    else None
                )
                reusable = True
                transferred = result["columns"] if payload is not None else descriptors
                header_bytes = reply_header_bytes if payload is not None else request_header_bytes
                wire_bytes = header_bytes + sum(item["bytes"] for item in transferred.values())
                return PayloadReply(meta=result["meta"], payload=payload, wire_bytes=wire_bytes)
            except TimeoutError as exc:
                raise TransferTimeout("TCP timed out") from exc
            except (OSError, EOFError) as exc:
                raise TransferError(f"TCP failed: {exc}", transient=True) from exc
            finally:
                with self._connections_lock:
                    holder.clear()
                    if reusable and not self._closed.is_set() and not cancelled.is_set():
                        self._idle[peer].append(connection)
                    else:
                        close_socket(connection)
                        self._connections.discard(connection)

        async with gate:
            if self._closed.is_set():
                raise TransferError("Payload client is unavailable")
            future = asyncio.get_running_loop().run_in_executor(self._executor, exchange)
            try:
                result = await asyncio.shield(future)
            except asyncio.CancelledError:
                cancelled.set()
                with self._connections_lock:
                    for connection in holder:
                        close_socket(connection)
                # The worker owns the source and destination views until it exits.
                while not future.done():
                    try:
                        await asyncio.shield(future)
                    except asyncio.CancelledError:
                        continue
                    except Exception:
                        break
                if not future.cancelled():
                    future.exception()
                raise
        if result is None:
            return await super().request(peer_info.address["zmq"], header, send=send)
        return result

    def shutdown(self):
        self._closed.set()
        if self._listener is not None:
            self._listener.close()
        with self._connections_lock:
            for connection in self._connections:
                close_socket(connection)
            self._idle.clear()
        self._executor.shutdown(wait=True)
        for thread in self._threads:
            thread.join()
        super().shutdown()
