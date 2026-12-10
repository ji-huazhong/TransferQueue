# Rust backend refactor validation

Three independently committed changes simplify the supported payload path:

- [Shared client resources](2026-12-11-shared-client-resources.md): physical
  endpoints retain explicit placement while sharing workers, copy executors,
  chunk admission and buffer caches per transport.
- [Single PUT layout preparation](2026-12-11-column-preparation.md): native
  columns use one preparation and submission path; generic-object and strided
  fallbacks expand metadata without preparing payloads again.
- [Structured read errors](2026-12-11-structured-read-errors.md): missing-data
  handling and incompatible-layout fallback use error codes instead of English
  message matching. Callback errors keep their original classification.

Public APIs, controller responsibilities, explicit placement, parser semantics,
output ownership, shutdown draining and configured budgets are preserved.
The refactor adds no workload-specific dispatch or benchmark tuning.

## Verification

Validation ran on a Linux x86_64 development server with Python 3.12.
The tested behavior is commit `3d0320c`; subsequent `735479c` only wraps layout
expressions and was verified to preserve the Python AST.

| Check | Result |
| --- | --- |
| Default-feature Rust suite | 203 passed, 11 diagnostic tests ignored |
| Full Python suite | 1,113 passed, 31 skipped, 4 warnings; 872.73 seconds |
| Python native/storage suite | 52 passed, 15 optional-backend cases skipped |
| Loaded native extension versus build artifact | SHA-256 matched |
| `python -m compileall -q transfer_queue tutorial tests` | Passed |
| Tracked shell scripts, `bash -n` | Both passed |
| `git diff --check` | Passed |

The UCX-enabled test binary compiles. The development container has no verbs
device nodes, so it cannot validate real RDMA execution. UCX over TCP was also
rejected by the existing RDMA backend contract; that attempt is not a passing
backend test. A separate real-RDMA regression is submitted and awaiting
scheduling. No RDMA runtime pass is claimed here.

## Pending throughput measurement

The Rust ZMQ/TCP matrix uses frozen baseline `43dcbae`, 16 storage units,
two nodes with eight GPUs each, ready connections and the original normal/complex
small, medium and large workloads. Profiling is disabled and each case keeps
four rounds including the first.

The retry is awaiting scheduling and has no measured throughput yet. It is a
baseline transport measurement, not evidence of a speedup from these refactors.
Per-round PUT/GET times and throughput, E2E throughput, and observed NIC details
will be recorded only after artifact validation.
