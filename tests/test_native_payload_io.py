import fcntl
import os
import socket
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

transfer = pytest.importorskip("transfer_queue._native_io").transfer


@pytest.mark.parametrize("timeout_mode", [None, 0.0, 3.0])
def test_many_vectors_roundtrip_with_short_io_and_unchanged_socket_mode(timeout_mode):
    data = [bytes([index % 251]) * 2048 for index in range(2101)]
    output = [bytearray(len(row)) for row in data]
    sender, receiver = socket.socketpair()
    with sender, receiver, ThreadPoolExecutor(2) as pool:
        sender.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)
        sender.settimeout(timeout_mode)
        receiver.settimeout(timeout_mode)
        flags = [fcntl.fcntl(sock.fileno(), fcntl.F_GETFL) for sock in (sender, receiver)]
        sending = pool.submit(transfer, sender.fileno(), [b"", *data], timeout=3)
        receiving = pool.submit(transfer, receiver.fileno(), [*output, bytearray()], receive=True, timeout=3)
        sent, received = sending.result(timeout=5), receiving.result(timeout=5)
        assert sent[0] == received[0] == sum(map(len, data))
        assert sent[1] >= 3 and received[1] >= 3
        assert flags == [fcntl.fcntl(sock.fileno(), fcntl.F_GETFL) for sock in (sender, receiver)]
        assert sender.gettimeout() == receiver.gettimeout() == timeout_mode
    assert output == data


def test_export_lifetime_and_descriptor_reuse_cannot_retarget_transfer():
    data = bytearray(b"x" * (4 * 1024 * 1024))
    sender, receiver = socket.socketpair()
    reused = None
    with sender, receiver, ThreadPoolExecutor(1) as pool:
        sender.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)
        receiver.settimeout(3)
        original = sender.fileno()
        future = pool.submit(transfer, original, [data], timeout=3)
        assert receiver.recv(1) == b"x"
        assert not future.done()
        with pytest.raises(BufferError):
            data.extend(b"tail")
        sender.close()
        try:
            reused = os.open(os.devnull, os.O_RDONLY)
            assert reused == original
            result = bytearray(b"x")
            while len(result) < len(data):
                result.extend(receiver.recv(min(256 * 1024, len(data) - len(result))))
            assert result == data and future.result(timeout=3)[0] == len(data)
        finally:
            if reused is not None:
                os.close(reused)
        data.extend(b"tail")


def test_shutdown_interrupts_blocked_sender_and_releases_exports():
    data = bytearray(b"x" * (4 * 1024 * 1024))
    sender, receiver = socket.socketpair()
    with sender, receiver, ThreadPoolExecutor(1) as pool:
        sender.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)
        receiver.settimeout(3)
        future = pool.submit(transfer, sender.fileno(), [data], timeout=3)
        assert receiver.recv(1) == b"x" and not future.done()
        sender.shutdown(socket.SHUT_RDWR)
        sender.close()
        with pytest.raises(OSError):
            future.result(timeout=2)
        data.extend(b"tail")


def test_partial_eof_preserves_unwritten_destination():
    sender, receiver = socket.socketpair()
    output = bytearray(b"_" * 32)
    with receiver:
        sender.sendall(b"abc")
        sender.close()
        with pytest.raises(EOFError):
            transfer(receiver.fileno(), [output], receive=True, timeout=1)
    assert output == b"abc" + b"_" * 29


def test_receive_timeout_on_blocking_python_socket():
    sender, receiver = socket.socketpair()
    with sender, receiver:
        started = time.monotonic()
        with pytest.raises(TimeoutError):
            transfer(receiver.fileno(), [bytearray(32)], receive=True, timeout=0.05)
        assert 0.04 <= time.monotonic() - started < 1


@pytest.mark.parametrize("value", [b"no-write", memoryview(bytearray(12))[::2]])
def test_receive_rejects_invalid_buffers_before_touching_socket(value):
    with pytest.raises(ValueError):
        transfer(-1, [value], receive=True)


@pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf")])
def test_invalid_timeouts(timeout):
    with pytest.raises(ValueError):
        transfer(-1, [], timeout=timeout)


def test_empty_vectors_require_no_io():
    assert transfer(-1, [b"", bytearray()]) == (0, 0, 0)


@pytest.mark.parametrize("single_export", [False, True])
def test_numpy_row_views_write_only_selected_output_rows(single_export):
    source = np.arange(35, dtype=np.int32).reshape(5, 7)
    output = np.full((15, 7), -1, dtype=np.int32)
    column = output[1::3].view(np.uint8)
    destinations = [column] if single_export else list(column)
    sender, receiver = socket.socketpair()
    with sender, receiver, ThreadPoolExecutor(1) as pool:
        sending = pool.submit(transfer, sender.fileno(), [source.view(np.uint8)])
        assert transfer(receiver.fileno(), destinations, receive=True)[0] == source.nbytes
        assert sending.result(timeout=3)[0] == source.nbytes
    assert np.array_equal(output[1::3], source)
    assert np.all(output[::3] == -1) and np.all(output[2::3] == -1)


def test_strided_columns_preserve_gaps_and_wire_order_across_short_io():
    sources, destinations, backings = [], [], []
    for rows, width, step in [(2111, 31, 3), (7, 19, 4), (19, 32, 2)]:
        source = np.arange(rows * step * width, dtype=np.uint8).reshape(rows * step, width)[1::step]
        source.flags.writeable = False
        backing = np.full((rows * step, width), 231, dtype=np.uint8)
        sources.append(source)
        destinations.append(backing[1::step])
        backings.append((backing, step))
    sender, receiver = socket.socketpair()
    with sender, receiver, ThreadPoolExecutor(2) as pool:
        sender.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)
        sending = pool.submit(transfer, sender.fileno(), sources, timeout=3)
        receiving = pool.submit(transfer, receiver.fileno(), destinations, receive=True, timeout=3)
        expected = sum(source.nbytes for source in sources)
        assert sending.result(timeout=5)[0] == expected
        assert receiving.result(timeout=5)[0] == expected
    for source, destination, (backing, step) in zip(sources, destinations, backings, strict=True):
        assert np.array_equal(source, destination)
        mask = np.ones(len(backing), dtype=bool)
        mask[1::step] = False
        assert np.all(backing[mask] == 231)


@pytest.mark.parametrize("receive", [False, True])
@pytest.mark.parametrize(
    "view",
    [
        np.zeros((8, 8), np.uint8)[::-1],
        np.zeros((8, 8), np.uint8)[:, ::2],
        np.lib.stride_tricks.as_strided(np.zeros(64, np.uint8), shape=(8, 8), strides=(4, 1)),
        np.lib.stride_tricks.as_strided(np.zeros(64, np.uint8), shape=(8, 8), strides=(0, 1)),
    ],
)
def test_invalid_row_layout_rejected_before_io(view, receive):
    with pytest.raises(ValueError):
        transfer(-1, [view], receive=receive)


def test_empty_strided_columns_require_no_socket():
    view = np.zeros((4, 3), np.uint8)[::2, :0]
    assert transfer(-1, [view], receive=True) == (0, 0, 0)


def test_strided_send_matches_existing_contiguous_wire_format():
    columns = [
        np.arange(96, dtype=np.uint8).reshape(12, 8)[1::3],
        np.arange(30, dtype=np.uint8).reshape(6, 5)[::2],
    ]
    expected = b"".join(column.tobytes() for column in columns)
    sender, receiver = socket.socketpair()
    with sender, receiver, ThreadPoolExecutor(1) as pool:
        sending = pool.submit(transfer, sender.fileno(), columns)
        received = bytearray()
        while len(received) < len(expected):
            received.extend(receiver.recv(len(expected) - len(received)))
        assert sending.result(timeout=3)[0] == len(expected)
    assert received == expected
