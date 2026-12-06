# Rust backend

Select the controller and payload implementation together:

```python
import transfer_queue as tq

tq.init({"rust_backend": True})
```

`TQ_RUST_BACKEND=1` enables Rust; `0` selects Python. The environment overrides
the config, whose default is `false`. Other environment values and non-boolean
config values are rejected before services start. `controller.backend` and
`TQ_CONTROLLER_BACKEND` have been removed. Attaching clients use the running
controller's resolved config, as before.

Rust mode uses SimpleStorage with `backend.SimpleStorage.transport: zmq`
(default) or `ucx` (requires a UCX-enabled build). Other storage backends and
SSD offload continue to use Python mode. Unsupported Rust combinations fail
before creating actors. The existing Rust controller keeps FIFO sampling and
warns that it ignores custom samplers.

The shared SimpleStorage manager still owns row routing, links, parser grouping,
controller notifications and checkpoint orchestration. Native payloads travel
directly to the storage service; the controller handles metadata only.
Each node hosts one native service and worker pool. Logical storage units retain
their configured count and order, with routing by global index modulo unit count.
Units on the same node share the endpoint and client connection pool, while
capacity, update publication, parser groups, checkpoints and metrics remain separate.
Administrative operations execute on the storage actor's node, including
streamed native checkpoints and selective row dump/load. Loading a native
storage checkpoint validates all rows before replacing the active store.

The optional `transfer_queue._rust` extension contains both native planes:

- `crates/controller` owns queue metadata, allocation, links, readiness and consumption.
- `crates/backend/rust/catalog.rs` binds that controller to Python.
- `crates/backend/rust` contains the native client, column storage and ZMQ/UCX transports.
- `storage_index.rs` indexes local payload columns; it does not schedule queue consumers.
- `transfer_queue/rust` adapts native operations to Python metadata and tensor types.

The data-plane implementation originates from
[tq_rust](https://github.com/ji-huazhong/tq_rust), revision
`bf17900fca021fab7ecb76f3217f1913efcc7888`. Its referenced Rust regression
fixtures are included with the crate so `cargo test --workspace` remains self-contained.

Build with `python -m pip install -e .`. Rust is optional for the default Python
backend; inspect build output and import `transfer_queue._rust` to verify the
extension was built. Native string construction uses the full CPython API, so
wheels are specific to the Python minor version used to build them.

For UCX, install UCX >= 1.23 headers and libraries, expose the RDMA devices to
the process, then run `TQ_BUILD_UCX=1 python -m pip install -e .` with
`PKG_CONFIG_PATH` pointing to that installation. An explicitly requested UCX
build fails if its dependencies are unavailable. The direct Cargo invocation is
`cargo build -p tq-backend --release --features ucx`. Payloads use RC with peer
error handling; there is no TCP fallback in UCX mode.

Run `cargo test --workspace` and `python -m pytest -q tests/test_rust_native.py`
to check the native build. Integration acceptance additionally requires the
queue API, sampler, checkpoint and transport tests on the selected backend.
