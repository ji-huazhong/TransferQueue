import fcntl
import socket
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import pytest

transfer = pytest.importorskip("transfer_queue._native_io").transfer


@contextmanager
def tcp_pair():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        with socket.create_connection(listener.getsockname(), timeout=3) as sender:
            receiver, _ = listener.accept()
            with receiver:
                yield sender, receiver


@pytest.mark.parametrize("lowat", [1, 64 * 1024, 256 * 1024, 1024 * 1024])
def test_vectored_tcp_coalescing_restores_options_and_handles_short_tail(lowat):
    data = [bytes([index % 251]) * 719 for index in range(2101)]
    outputs = [bytearray(len(value)) for value in data]
    with tcp_pair() as (sender, receiver), ThreadPoolExecutor(1) as pool:
        sender.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)
        receiver.settimeout(0.1)
        receiver.setsockopt(socket.SOL_SOCKET, socket.SO_RCVLOWAT, 3)
        flags = fcntl.fcntl(receiver.fileno(), fcntl.F_GETFL)
        sending = pool.submit(transfer, sender.fileno(), data, timeout=5)
        received = transfer(receiver.fileno(), outputs, receive=True, receive_lowat=lowat, timeout=5)
        assert received[0] == sending.result(timeout=6)[0] == sum(map(len, data))
        assert outputs == data
        assert receiver.getsockopt(socket.SOL_SOCKET, socket.SO_RCVLOWAT) == 3
        assert receiver.gettimeout() == 0.1
        assert fcntl.fcntl(receiver.fileno(), fcntl.F_GETFL) == flags


def test_short_header_with_large_threshold_does_not_wait_for_extra_bytes():
    with tcp_pair() as (sender, receiver):
        sender.sendall(b"header12")
        output = bytearray(8)
        assert transfer(receiver.fileno(), [output], receive=True, receive_lowat=262144, timeout=0.5)[0] == 8
        assert output == b"header12"


def test_threshold_above_receive_buffer_does_not_deadlock():
    data = b"x" * (512 * 1024 + 123)
    with tcp_pair() as (sender, receiver), ThreadPoolExecutor(1) as pool:
        receiver.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
        output = bytearray(len(data))
        sending = pool.submit(transfer, sender.fileno(), [data], timeout=5)
        assert transfer(receiver.fileno(), [output], receive=True, receive_lowat=1048576, timeout=5)[0] == len(data)
        assert sending.result(timeout=6)[0] == len(data)
        assert output == data


def test_low_water_restored_after_idle_timeout():
    with tcp_pair() as (_, receiver):
        original = receiver.getsockopt(socket.SOL_SOCKET, socket.SO_RCVLOWAT)
        start = time.monotonic()
        with pytest.raises(TimeoutError):
            transfer(receiver.fileno(), [bytearray(1 << 20)], receive=True, receive_lowat=262144, timeout=0.05)
        assert 0.04 <= time.monotonic() - start < 1
        assert receiver.getsockopt(socket.SOL_SOCKET, socket.SO_RCVLOWAT) == original


def test_eof_below_threshold_preserves_partial_payload_and_restores_option():
    with tcp_pair() as (sender, receiver):
        original = receiver.getsockopt(socket.SOL_SOCKET, socket.SO_RCVLOWAT)
        sender.sendall(b"abc")
        sender.shutdown(socket.SHUT_WR)
        output = bytearray(b"_" * 32)
        with pytest.raises(EOFError):
            transfer(receiver.fileno(), [output], receive=True, receive_lowat=262144, timeout=0.5)
        assert output == b"abc" + b"_" * 29
        assert receiver.getsockopt(socket.SOL_SOCKET, socket.SO_RCVLOWAT) == original


def test_shutdown_interrupts_low_water_wait():
    with tcp_pair() as (_, control):
        control.shutdown(socket.SHUT_RDWR)
        shutdown_lowat = control.getsockopt(socket.SOL_SOCKET, socket.SO_RCVLOWAT)
    with tcp_pair() as (_, receiver), ThreadPoolExecutor(1) as pool:
        original = receiver.getsockopt(socket.SOL_SOCKET, socket.SO_RCVLOWAT)
        future = pool.submit(
            transfer, receiver.fileno(), [bytearray(1 << 20)], receive=True, receive_lowat=262144, timeout=5
        )
        deadline = time.monotonic() + 2
        while receiver.getsockopt(socket.SOL_SOCKET, socket.SO_RCVLOWAT) == original:
            assert time.monotonic() < deadline
            time.sleep(0.001)
        receiver.shutdown(socket.SHUT_RDWR)
        with pytest.raises(EOFError):
            future.result(timeout=1)
        assert receiver.getsockopt(socket.SOL_SOCKET, socket.SO_RCVLOWAT) == shutdown_lowat


@pytest.mark.parametrize("options", [dict(receive_lowat=64), dict(receive=True, receive_lowat=2**31)])
def test_invalid_coalescing_options_rejected_before_io(options):
    with pytest.raises(ValueError):
        transfer(-1, [bytearray(8)], **options)
