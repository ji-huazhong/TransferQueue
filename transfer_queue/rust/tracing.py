# SPDX-License-Identifier: Apache-2.0
"""Private diagnostic scopes; no payload/key values are recorded."""

import gc
import threading
from contextlib import contextmanager
from functools import wraps

from transfer_queue import _rust


class _Disabled:
    def __enter__(self):
        return self

    def set_bytes(self, _bytes):
        pass

    def __exit__(self, *_args):
        return False


_DISABLED = _Disabled()

# Only the diagnostic actor wrapper enters this scope. Reference counting keeps
# overlapping/nested observations from registering duplicate GC callbacks.
# Nothing calls collect(), changes thresholds, or enables/disables GC. This
# measures collections at their original location inside the timed workload.
_GC_USERS = 0
_GC_LOCK = threading.RLock()
_GC_SCOPES = {}


def _gc_event(phase, info):
    key = (threading.get_ident(), info["generation"])
    if phase == "start" and _rust.trace_enabled():
        scope = _rust.trace_scope(f"python.gc.generation{info['generation']}")
        scope.__enter__()
        _GC_SCOPES[key] = scope
    elif phase == "stop":
        scope = _GC_SCOPES.pop(key, None)
        if scope is not None:
            scope.__exit__(None, None, None)


@contextmanager
def observe_gc():
    """Observe natural GC intervals; never change GC policy or initiate GC."""
    global _GC_USERS
    if not _rust.trace_enabled():
        yield
        return
    with _GC_LOCK:
        if _GC_USERS == 0:
            gc.callbacks.append(_gc_event)
        _GC_USERS += 1
    try:
        yield
    finally:
        with _GC_LOCK:
            _GC_USERS -= 1
            if _GC_USERS == 0:
                gc.callbacks.remove(_gc_event)


def stage(name, byte_count=0):
    return _rust.trace_scope(name, byte_count) if _rust.trace_enabled() else _DISABLED


def api(name):
    def decorate(function):
        @wraps(function)
        def call(*args, **kwargs):
            if not _rust.trace_enabled():
                return function(*args, **kwargs)
            with _rust.trace_scope(name, 0, True):
                return function(*args, **kwargs)

        return call

    return decorate


def timed(name, result_bytes=None):
    def decorate(function):
        @wraps(function)
        def call(*args, **kwargs):
            if not _rust.trace_enabled():
                return function(*args, **kwargs)
            with stage(name) as scope:
                result = function(*args, **kwargs)
                if result_bytes is not None:
                    scope.set_bytes(result_bytes(result))
                return result

        return call

    return decorate


def actor_method(function, operation):
    """Diagnostic wrapper installed before Ray decorates the unchanged upstream actor."""

    # Ray unwraps decorators and rebuilds signatures in workers. Keep the context
    # parameter in the real function signature, not in __signature__/__wrapped__.
    def wrapped(self, *args, _tq_trace_context, **kwargs):
        with _rust.trace_scope(f"actor.{operation}", api=True, context=_tq_trace_context):
            with observe_gc():
                return function(self, *args, **kwargs)

    wrapped.__name__ = function.__name__
    return wrapped
