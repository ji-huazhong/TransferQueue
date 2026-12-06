# Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2026 The TransferQueue Team
# SPDX-License-Identifier: Apache-2.0
"""Trace the original E2E runner, including actor dispatch and result destruction.

Accepts the original perftest arguments. Set TQ_TRACE_DIR to an absolute output
directory. Traced timings include instrumentation and are diagnostic only.
"""

import importlib.util
import os
import sys
from pathlib import Path

import ray

from transfer_queue import _rust
from transfer_queue.rust.tracing import actor_method, api


class Method:
    def __init__(self, method, operation, pending):
        self.method, self.operation, self.pending = method, operation, pending

    def remote(self, *args, **kwargs):
        scope = _rust.trace_scope(f"driver.{self.operation}", api=True)
        scope.__enter__()
        try:
            reference = self.method.remote(*args, **kwargs, _tq_trace_context=_rust.trace_context())
        except BaseException:
            scope.__exit__(*sys.exc_info())
            raise
        self.pending[reference] = scope
        return reference


class Actor:
    def __init__(self, actor, pending):
        self.actor, self.pending = actor, pending

    def __getattr__(self, name):
        method = getattr(self.actor, name)
        if name in ("put", "get_data"):
            return Method(method, "put" if name == "put" else "get", self.pending)
        return method


def main():
    directory = os.environ.get("TQ_TRACE_DIR")
    if not directory or not Path(directory).is_absolute():
        raise ValueError("Set TQ_TRACE_DIR to an absolute directory; this runner is diagnostic only")
    original_remote, original_get = ray.remote, ray.get
    pending = {}

    def decorate(cls):
        initialize_actor = cls.initialize

        def initialize(self):
            import transfer_queue as tq

            # The public span ends with its return; the unchanged actor span
            # also includes releasing its local result before returning to Ray.
            tq.kv_batch_put = api("api.put")(tq.kv_batch_put)
            tq.kv_batch_get = api("api.get")(tq.kv_batch_get)
            return initialize_actor(self)

        cls.initialize = initialize
        for name, operation in (("put", "put"), ("get_data", "get")):
            setattr(cls, name, actor_method(getattr(cls, name), operation))
        # Existing Ray workers do not inherit the diagnostic driver's new env.
        return original_remote(runtime_env={"env_vars": {"TQ_TRACE_DIR": directory}})(cls)

    path = Path(__file__).resolve().parents[1] / "performance_test" / "perftest.py"
    spec = importlib.util.spec_from_file_location("tq_traced_perftest", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    ray.cloudpickle.register_pickle_by_value(module)
    try:
        ray.remote = decorate
        spec.loader.exec_module(module)
    finally:
        ray.remote = original_remote

    initialize_clients = module.TQThroughputTester._initialize_clients

    def initialize_traced(self):
        initialize_clients(self)
        self.writer = Actor(self.writer, pending)
        self.reader = Actor(self.reader, pending)

    def get(reference, *args, **kwargs):
        scope = pending.pop(reference, None) if isinstance(reference, ray.ObjectRef) else None
        try:
            result = original_get(reference, *args, **kwargs)
        except BaseException:
            if scope is not None:
                scope.__exit__(*sys.exc_info())
            raise
        if scope is not None:
            scope.__exit__(None, None, None)
        return result

    module.TQThroughputTester._initialize_clients = initialize_traced
    ray.get = get
    try:
        module.main()
        if pending:
            raise RuntimeError("unjoined traced Ray call")
    finally:
        ray.get = original_get
        _rust.trace_flush()


if __name__ == "__main__":
    main()
