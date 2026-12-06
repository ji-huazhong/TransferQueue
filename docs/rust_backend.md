# Rust backend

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

For UCX, install its headers and libraries. The direct Cargo invocation is
`cargo build -p tq-backend --release --features ucx`.

Run `cargo test --workspace` and `python -m pytest -q tests/test_rust_native.py`
to check the native build. Integration acceptance additionally requires the
queue API, sampler, checkpoint and transport tests on the selected backend.
