// SPDX-License-Identifier: Apache-2.0
#ifndef TQ_UCX_RMA_H
#define TQ_UCX_RMA_H
#include <stddef.h>
#include <stdint.h>
#include "ucx_trace.h"

typedef struct tq_ucx tq_ucx;
typedef struct tq_region tq_region;
typedef struct tq_remote_region tq_remote_region;
typedef struct tq_ucx_read_engine tq_ucx_read_engine;
typedef struct tq_ucx_read_batch tq_ucx_read_batch;

typedef struct {
    void *target;
    size_t length;
    tq_region *local;
    tq_remote_region *remote;
    size_t source_offset;
} tq_ucx_read;

typedef struct {
    size_t submitted, completed, completed_bytes;
    size_t peak_operations, peak_bytes;
} tq_ucx_read_stats;

// RMA uses PEER endpoints and requires the selected minimum UCX API/runtime.
// Existing TAG channels remain unchanged; no NONE-mode product fallback.
int tq_ucx_rma_supported(void);
// All peers created this way share one serialized RPC owner and worker.
// Independent owners share a SERIALIZED worker through a per-call mutex.
// Bootstrap exchanges each local receive tag before connecting the endpoint.
tq_ucx *tq_ucx_open_peer(tq_ucx *existing, const char **error);
uint64_t tq_ucx_receive_tag(tq_ucx *channel);
int tq_ucx_set_send_tag(tq_ucx *channel, uint64_t tag);
void tq_ucx_fail(tq_ucx *channel);
tq_ucx *tq_ucx_open_rma(const char **error, int tracing);
int tq_ucx_region_pack(tq_ucx *channel, tq_region *region, void **key, size_t *length);
void tq_ucx_key_release(void *key);
int tq_ucx_remote_unpack(tq_ucx *channel, const void *key, uint64_t address,
                         size_t length, tq_remote_region **remote);
void tq_ucx_remote_release(tq_remote_region *remote);

// One engine per serialized owner. No new thread/context. Channel, immutable
// read descriptors, regions, remote keys, destinations and trace arrays must
// outlive their batch; channel/observation must outlive the engine. Begin never
// posts DMA, and validates against all retained batches' destination ranges.
// Completed but unreleased batches still consume batch/descriptor capacity.
int tq_ucx_read_engine_create(tq_ucx *channel, size_t max_batches,
                              size_t max_operations, size_t max_bytes,
                              size_t max_reads, tq_ucx_progress *observation,
                              tq_ucx_read_engine **engine);
int tq_ucx_read_begin(tq_ucx_read_engine *engine, const tq_ucx_read *reads,
                      size_t count, double timeout, tq_ucx_frame *traces,
                      tq_ucx_read_batch **batch);
// A normal poll is one bounded refill/progress turn; no waiting for one batch.
// Returns INPROGRESS, OK (all finished), or an error after owner-wide drain.
int tq_ucx_read_poll(tq_ucx_read_engine *engine);
int tq_ucx_read_result(tq_ucx_read_batch *batch, tq_ucx_read_stats *stats);
int tq_ucx_read_engine_stats(tq_ucx_read_engine *engine, tq_ucx_read_stats *stats);
int tq_ucx_read_release(tq_ucx_read_batch *batch); // BUSY until terminal/drained
// Cancellation affects every unfinished batch on the owner. Exceptional drain
// may block until UCX confirms completion. Never cancel RMA via request_cancel.
int tq_ucx_read_cancel(tq_ucx_read_engine *engine);
void tq_ucx_read_engine_destroy(tq_ucx_read_engine *engine); // drains before free

// Serialized owner only. All handles and backing allocations must stay alive
// throughout the call. The complete descriptor set is validated before DMA.
// On errors: close all owner PEER endpoints, then drain every submitted request before
// returning. Never use ucp_request_cancel for RMA. Success reports all bytes.
int tq_ucx_readv(tq_ucx *channel, const tq_ucx_read *reads, size_t count,
                size_t max_operations, size_t max_bytes, double timeout,
                tq_ucx_frame *traces, tq_ucx_progress *progress,
                tq_ucx_read_stats *stats);
#endif
