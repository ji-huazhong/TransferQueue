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
storage checkpoint validates every unit's file before replacing any unit.
Keep checkpoint files immutable throughout restore. The format is specific to
the selected backend; use the public dump/load API to move data between modes
or storage topologies.

The optional `transfer_queue._rust` extension contains both native planes:

- The root `Cargo.toml` and `build.rs` build one crate from `rust/lib.rs`, matching `tq_rust`.
- `rust/controller.rs` and `rust/controller/` own queue metadata, allocation, links, readiness and consumption.
- `rust/catalog.rs` binds that controller to Python.
- `rust/` also contains the native client, column storage and ZMQ/UCX transports.
- `storage_index.rs` indexes local payload columns; it does not schedule queue consumers.
- `transfer_queue/rust` adapts native operations to Python metadata and tensor types.

The data-plane implementation originates from
[tq_rust](https://github.com/ji-huazhong/tq_rust), revision
`bf17900fca021fab7ecb76f3217f1913efcc7888`. Its referenced Rust regression
fixtures live in `scripts/diagnostics/` and `scripts/fixtures/`, so `cargo test` remains self-contained.

Build with `python -m pip install -e .`. Rust is optional for the default Python
backend; inspect build output and import `transfer_queue._rust` to verify the
extension was built. Native string construction uses the full CPython API, so
wheels are specific to the Python minor version used to build them.

Build each native wheel on the destination architecture with its Python version.
For example, a `cp313-cp313-linux_x86_64` wheel targets Linux CPython 3.13 on
x86_64; ARM64 needs an `aarch64` wheel. The Linux release workflow covers both
architectures and Python 3.10–3.14 for ZMQ. UCX deployments also need compatible
UCX libraries and an RDMA-capable environment; that release matrix does not
establish UCX compatibility.

Keep one set of deployment scripts and separate runtime bundles by architecture
and Python ABI. Before scheduling a benchmark, validate its unpacked bundle
against the destination, including every dependency wheel:

```sh
python scripts/performance_test/check_runtime_bundle.py runtime-manifest.json runtime/ \
    --architecture aarch64 --python-version 3.13 --glibc 2.32
```

The manifest contains `architecture`, `python_abi` (for example `cp313`), and
`wheels`, a mapping of wheel filenames to SHA-256 digests. Run the same command
without target options on each destination before installation to check its
actual interpreter tags. The checker rejects mismatched tags, checksums and ELF
architectures, including libraries inside wheels and loose native libraries.
It checks declared manylinux compatibility; a plain `linux_*` tag carries no
glibc compatibility promise. Native imports and transport tests on the target
remain required. Runtime packages are deployment artifacts, not repository data.

For UCX, install UCX >= 1.23 headers and libraries, expose the RDMA devices to
the process, then run `TQ_BUILD_UCX=1 python -m pip install -e .` with
`PKG_CONFIG_PATH` pointing to that installation. An explicitly requested UCX
build fails if its dependencies are unavailable. The direct Cargo invocation is
`cargo build --release --features ucx`. Payloads use RC with peer
error handling; there is no TCP fallback in UCX mode.

The backend configures UCX RoCE reachability as `all` by default. Container
network namespaces may omit RDMA routes or expose subnet masks that do not
describe the fabric, so local route/subnet checks can reject reachable peers.
This context-local default requires no environment variable and leaves the
process environment unchanged. Explicit `UCX_IB_ROCE_REACHABILITY_MODE` values
retain UCX's behavior; its legacy `UCX_IB_ROCE_LOCAL_SUBNET` option also applies.
Device selection remains under UCX configuration. Skipping the precheck does
not establish connectivity: `connection_mode: ready` still requires every
planned connection to complete a protocol ping, and real failures still raise.

UCX always uses the reference implementation's direct RMA path. No separate
CLI flag or environment variable is required. The native client's
`startup_metrics["direct_rma"]` records the selected execution path.

For Linux deployments, enable transparent huge pages in `madvise` mode on both
client and storage hosts; see the [memory configuration recommendation](../README.md#recommended-linux-memory-configuration-for-rust-ucx).
The native copy path automatically advises eligible private buffers when the
system and process permit THP. No new TQ switch or host-policy changes are made
by the library. Availability and performance depend on the kernel and memory
state; this does not register final output tensors for RDMA.

Run `cargo test --locked` and `python -m pytest -q tests/test_rust_native.py`
to check the native build. Integration acceptance additionally requires the
queue API, sampler, checkpoint and transport tests on the selected backend.

`backend.SimpleStorage.native_workers` defaults to 64. It sets native ZMQ
worker threads or UCX connection slots per storage node. Each client can hold
eight UCX connections, and storage administration holds one more; size this
limit for all concurrent clients. On an RDMA host, run
`TQ_TEST_UCX=1 python -m pytest -q tests/test_rust_storage.py` to check this topology.

Set `backend.SimpleStorage.connection_mode: ready` to prepare each local Rust
client's existing connection pool during `tq.init()`. The default is `lazy`.
Every planned connection completes a read-only protocol ping before initialization
returns; the same connections serve later requests. Storage units sharing an
endpoint still share one pool. Attached processes use the running controller's
config and prepare their own pools, so call `tq.init()` in each process before
admitting requests. An implicit attach on the first request still pays this cost.

Initialization logs report `connection_mode`, `prepared_connections`, pool limits
and `seconds` from the native client's `startup_metrics`. Preparation failure
closes the partially prepared pools and raises; it does not silently use lazy mode.
Ready clients occupy connection slots even while idle. For UCX, readiness also
allocates and registers the owner's receive windows; later GETs reuse them across
request shapes and target nodes. Lazy clients prepare the windows on their first
GET. Closing the owner drains transfers and copies before releasing registrations.

The readiness ping also prepares the server's payload window from its existing
shared `cache_bytes` budget, using the negotiated transfer size. PUT receives and
GET exports reuse this allocation by changing its slot layout after completion.
Preparation can retain two slots, one slot, or none when cache credit is unavailable;
ordinary requests retain the existing uncached path. No additional cache allowance
is created per connection. This moves allocation and registration into initialization
and can increase idle resident memory or reduce credit available for other cached
buffers. Ordinary health pings do not prepare payload memory.

Receive windows share the existing client-wide `TQ_UCX_READ_BYTES` ceiling,
divided among planned I/O owners. They remain separate from the `cache_bytes`
payload cache, including when that cache is disabled. Idle resident memory can
therefore increase after initialization without raising either configured ceiling.
Final output tensors, source exports and data copies still belong to the request.
Measure initialization, first request and their combined latency separately:
preinitialization moves connection and receive-window preparation to startup and
does not eliminate that work.

Current limits inherited from the native data plane:

- Host memory only; application tensors are copied to CPU before native transfer.
- PUT/GET use a 64 MiB chunk budget. A single row that exceeds that budget is
  rejected; large rows and metadata are not fragmented across packets.
- Admission budgets cover in-flight payload or RDMA Read windows. GET output
  columns and temporary assembly inputs have separate lifetimes and may exceed
  that credit; these settings do not bound total resident memory.
- A PUT parser runs once per logical unit and must fit in one chunk. UPDATE
  stages and validates all values for one logical unit before publishing them,
  but the request must fit in one packet. Packets are limited to 256 MiB.
- Storage metrics count wire operations, including parser failures. They do not
  measure the full public API, Python preparation or final output materialization.
- Existing controller identity, ordering and failure semantics are retained.
  There is no new row-generation protocol, automatic retry of uncertain writes,
  shared process-wide memory grant, or adaptive resource policy.

These limits mean the integration is not yet the full acceptance of
`formal-design.md`: large-value fragmentation, shared resource grants and
cross-node RDMA/failure/performance validation remain separate work. The
reference implementation's performance measurements are not measurements of
this integrated backend.

Integration validation on 2026-12-06 used TensorDict 0.14.3 and Torch 2.15.0:

| Check | Environment | Result |
| --- | --- | --- |
| `python -m pytest -q` | macOS arm64, Python 3.12 | 1028 passed, 18 skipped |
| `TQ_RUST_BACKEND=1 python -m pytest -q tests/test_rust_config.py tests/test_rust_storage.py tests/test_rust_native.py tests/test_rust_controller.py tests/e2e` | Linux x86_64 Notebook, Python 3.13, ZMQ | 246 passed, 9 skipped |
| `cargo test --locked` | macOS arm64 | 152 passed, 3 diagnostic tests ignored |
| UCX build and test compilation | Linux x86_64, UCX 1.23 | Extension and all test targets compiled; RDMA execution unverified |

`compileall`, changed-file Ruff, workspace Clippy with warnings denied (default
and UCX builds), Rust formatting, and CI shell syntax checks passed. Rust E2E
skips cover SSD offload, RankAware streaming and Mooncake-specific tests.
The Notebook container does not expose RDMA devices; UCX compilation does not
establish transport correctness or performance on RDMA. The full Python-version
wheel matrix is configured in CI and has not been run locally.
