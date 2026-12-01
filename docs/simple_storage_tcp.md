# SimpleStorage native TCP transport

SimpleStorage can use a Rust TCP data path for dense CPU tensors. The Python
controller continues to manage metadata and routing. The client and storage
units use persistent TCP connections; irregular tensors, non-tensor values,
parsers and updates use the existing ZMQ transport.

Install TransferQueue from source with a Rust toolchain available. The optional
`transfer_queue._native_io` extension is built by the normal package build. If
it is unavailable, selecting TCP raises an error during initialization.

Linux x86_64 and aarch64 use the same source and protocol. Wheels must match
both the machine architecture and the CPython version: for example,
`cp313-cp313-manylinux_2_28_aarch64` on an ARM64 Python 3.13 node. The native
buffer API uses the full CPython ABI, so the combined wheel is not `abi3`.
The wheel workflow builds and tests both architectures on native runners for
Python 3.10 through 3.14, including installed-wheel transport and public KV
tests. An x86_64 wheel must never be reused on aarch64 nodes.

```python
from omegaconf import OmegaConf
import transfer_queue as tq

tq.init(OmegaConf.create({
    "backend": {
        "storage_backend": "SimpleStorage",
        "SimpleStorage": {
            "num_data_storage_units": 16,
            "payload_transfer": {
                "backend": "tcp",
                "max_inflight_per_peer": 4,
                "chunk_bytes": 256 * 1024 * 1024,
                "io_workers": 64,
                "receive_lowat": 0,
            },
        },
    },
}))
```

Every client and storage worker must have the same version installed, using
the wheel for its architecture and interpreter. The node
addresses and ports advertised by the storage units must be reachable by the
clients. Use the usual `kv_batch_put` and `kv_batch_get` APIs.

PUT sends row views directly through vectored I/O. GET can receive into the
final output tensor when the requested rows form a regular selection. Actual
response descriptors are validated before writing; other layouts use the
existing assembly path. For nonoverlapping rows, Python exports one buffer per
column and Rust expands its row strides into socket vectors after releasing
the GIL. Broadcast or overlapping rows retain individual row exports. This
avoids creating a Python buffer object for every row and preserves wire order.
Rust releases the GIL during socket I/O and keeps
buffer exports alive until the operation finishes, including cancellation.

Large requests are split into bounded chunks. Each completed request takes the
next chunk, up to `max_inflight_per_peer` per storage unit. Rows larger than
`chunk_bytes` remain whole. Parser requests keep their full unit batch, and PUT
requests with repeated indexes retain write order. More concurrency also
increases active sockets, threads and receive-buffer memory.

`receive_lowat` optionally batches receive readiness using `SO_RCVLOWAT`.
It defaults to zero because throughput depends on the target kernel and
network. A nonzero value is bounded by the remaining payload and the socket
receive buffer; the original option is restored after each transfer. Validate
PUT and GET independently before enabling it.

Run the native transport and public API checks with:

```sh
python -m pytest -q tests/test_native_payload_io.py tests/test_native_receive_coalescing.py tests/test_tcp_payload_transfer.py tests/test_tcp_storage_manager.py
TQ_TEST_BACKEND=SimpleStorage TQ_TEST_PAYLOAD_TRANSPORT=tcp TQ_CONTROLLER_BACKEND=python python -m pytest -q tests/e2e/test_kv_interface_e2e.py
```

Local correctness and build checks do not establish network throughput.
Performance acceptance requires the deployment's actual topology, payloads,
ordinary API timings, and an independent TCP calibration on the same nodes.
