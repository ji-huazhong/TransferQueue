# Preserve read error codes through every boundary

The adapter previously selected heterogeneous-row fallback and missing-key
handling by searching English error messages. A user callback containing the
same words could therefore be misclassified, and wording changes could alter
control flow.

The native response now carries an optional error code alongside its unchanged
message. Server rejections, snapshot setup, batch merging and direct reads
preserve it through Python exceptions. The adapter uses that code for fallback
and missing-data handling. Existing ValueError and RuntimeError base classes,
source-lease cleanup, failure draining and error metrics remain unchanged.
Responses without a code remain generic errors.

Validation on Linux: 203 default-feature Rust tests passed, 52 Python
storage/native tests passed with 15 optional cases skipped, including the new
missing-data/callback classification case. The UCX-enabled test binary
compiles. Runtime UCX validation cannot run on the development container because
it has no verbs device nodes; attempting TCP transports for UCX was rejected by
the existing backend contract. RDMA validation requires the optional-backend
execution environment and is not claimed by these results.
