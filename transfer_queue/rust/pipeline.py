# SPDX-License-Identifier: Apache-2.0
"""Ordered chunk overlap with admission shared by every call on one client."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from threading import Lock

from transfer_queue import _rust


class ChunkBudget:
    def __init__(self, capacity, slots, timeout):
        self.capacity, self.slots, self.timeout = capacity, slots, timeout
        self._native = _rust._ChunkBudget(capacity, slots, timeout)
        self._executor_lock = Lock()
        self._closed = False
        self._executor = None

    def submit(self, call, *args):
        self._native.check_open()
        with self._executor_lock:
            if self._closed:
                raise RuntimeError("client closed")
            if self._executor is None:
                self._executor = ThreadPoolExecutor(max_workers=self.slots, thread_name_prefix="tq-chunk")
            return self._executor.submit(call, *args)

    def acquire(self, weight, *, wait):
        return self._native.reserve(max(1, weight), wait)

    @property
    def _usage(self):
        return self._native.usage()

    @property
    def _live(self):
        return self._usage[1]

    def close(self):
        if not self._native.close():
            return  # Preserve inherited client.close() without taking its locks.
        with self._executor_lock:
            self._closed = True
            executor = self._executor
        if executor is not None:
            # Each API drains its own work before returning. Closing admission
            # does not wait for or join unrelated callers holding output credit.
            executor.shutdown(wait=False, cancel_futures=True)


def run_chunks(call, consume, plans, budget):
    """Reserve before encoding; release after consuming or draining each call.

    Each plan is (start, stop, expected payload bytes). Slots and bytes bound all
    calls on the client, including completed responses awaiting consumption.
    The shared executor also bounds Python workers across concurrent API calls.
    """
    if len(plans) == 1 or budget.slots == 1:
        for start, stop, weight in plans:
            permit = budget.acquire(weight, wait=True)
            try:
                consume(call(start, stop))
            finally:
                permit.release()
        return

    run_submissions(lambda start, stop: budget.submit(call, start, stop), consume, plans, budget)


def run_submissions(submit, consume, plans, budget):
    """Drive owned native tickets or executor futures under the same admission.

    Submission must return a result()/cancel() handle, with no borrowed input.
    A native ticket cannot cancel an accepted write; result() still drains it.
    No Python worker is created here. Bytes stay reserved through consumption.
    """
    pending = deque()
    index = 0
    try:
        while pending or index < len(plans):
            while len(pending) < budget.slots and index < len(plans):
                start, stop, weight = plans[index]
                # Never wait for admission while retaining a result whose
                # consumption could free the very capacity being waited on.
                permit = budget.acquire(weight, wait=not pending)
                if permit is None:
                    break
                try:
                    future = submit(start, stop)
                except BaseException:
                    permit.release()
                    raise
                pending.append((future, permit))
                del future
                del permit
                index += 1
            consume(pending[0][0].result())
            future, permit = pending.popleft()
            # Do not retain the previous Future's payload after admission frees.
            del future
            permit.release()
            del permit
    finally:
        for entry in pending:
            entry[0].cancel()
        entry = None
        # Errors and close must drain native calls before admitting more work.
        # result() handles both cancelled and completed futures; wait() can miss
        # queued futures cancelled by executor.shutdown before worker admission.
        for entry in pending:
            try:
                entry[0].result()
            except BaseException:
                pass  # Preserve the original RPC/consumer exception.
        entry = None
        while pending:
            future, permit = pending.popleft()
            del future
            permit.release()
            del permit
