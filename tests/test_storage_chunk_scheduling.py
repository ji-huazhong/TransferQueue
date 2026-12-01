import asyncio

import pytest

import transfer_queue.storage.managers.simple_storage_manager as manager


@pytest.mark.asyncio
async def test_fast_workers_take_remaining_chunks_while_one_is_slow(monkeypatch):
    blocked = asyncio.Event()
    release = asyncio.Event()
    drained = asyncio.Event()
    visited = []
    active = peak = 0

    async def transfer(start, stop):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        visited.append((start, stop))
        try:
            if start == 0:
                blocked.set()
                await release.wait()
            else:
                await blocked.wait()
                await asyncio.sleep(0)
                if len(visited) == 20:
                    drained.set()
        finally:
            active -= 1

    pending = asyncio.create_task(manager._run_chunks(100, 5, transfer, parallelism=4))
    try:
        await asyncio.wait_for(drained.wait(), 3)
        assert not pending.done()
        assert peak == 4
        assert sorted(visited) == [(start, start + 5) for start in range(0, 100, 5)]
    finally:
        release.set()
        await pending


@pytest.mark.asyncio
async def test_chunk_failure_is_reported_after_other_workers_drain(monkeypatch):
    entered = asyncio.Event()
    release = asyncio.Event()
    finished = []

    async def transfer(start, stop):
        if start == 0:
            await entered.wait()
            raise ValueError("storage rejected chunk")
        entered.set()
        await release.wait()
        finished.append(start)

    pending = asyncio.create_task(manager._run_chunks(3, 1, transfer, parallelism=2))
    try:
        await asyncio.wait_for(entered.wait(), 3)
        await asyncio.sleep(0)
        assert not pending.done()
    finally:
        release.set()
    with pytest.raises(ValueError, match="storage rejected chunk"):
        await pending
    assert finished == [1, 2]
