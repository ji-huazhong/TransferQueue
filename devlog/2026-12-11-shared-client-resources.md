# Share native client resources across storage endpoints

The payload adapter previously created a complete native client per physical
endpoint. Each target therefore multiplied copy workers, cached payload buffers
and chunk admission limits. The existing native peer pool now owns those
resources once per transport, and endpoint views preserve explicit storage
placement without hashing keys onto another target.

TCP uses the same bounded owner pool as UCX. Connections still address each
physical peer, while logical storage units do not create additional pools.
Shutdown closes the owner after outstanding adapter work drains. Endpoint views
retain the owner lifetime; constructor failures close already created owners.

Validation on Linux: 203 Rust tests passed (11 diagnostic tests ignored);
51 Python storage/native tests passed (15 optional-backend tests skipped), and
compileall passed. Coverage includes explicit placement, repeated rows, independent
outputs and draining earlier operations after a later submission fails. The two
failure-injection tests now inject an independently rejected submission instead
of closing every peer's shared owner. Full Python and optional UCX regression
are tracked separately; this change has no new E2E throughput claim.
