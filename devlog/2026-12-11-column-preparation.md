# Prepare PUT column layouts once

PUT previously scanned the batch to select a dense-only path, prepared expanded
row metadata for other columns, then reconstructed compact native layouts.
Column preparation now returns compact descriptors and borrowed owners together
when native batching is enabled. Supported dense, jagged, selected-row and string
columns share one native submission path. A mixed batch requiring generic object
encoding or strided-row normalization expands metadata once and retains bounded
chunk encoding; no whole-batch payload normalization is introduced.

The change removes one preparation flag and the duplicate dense dispatch branch.
Linux storage/native regression: 51 passed, 15 optional-backend cases skipped.
Existing cases cover mixed dense/ragged/object batches, strided and selected-row
borrowing, chunk boundaries, parser limits and output independence. Public API,
chunk budgets and benchmark conditions are unchanged. No new throughput claim.
