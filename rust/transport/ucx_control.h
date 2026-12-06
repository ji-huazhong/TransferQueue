// SPDX-License-Identifier: Apache-2.0
#ifndef TQ_UCX_CONTROL_H
#define TQ_UCX_CONTROL_H
#include <stddef.h>
#include "ucx_trace.h"

typedef struct tq_ucx tq_ucx;
typedef struct tq_region tq_region;
typedef struct tq_ucx_receive tq_ucx_receive;

// One outstanding exact-length TAG receive per endpoint. Owner-thread only;
// buffer, registration, channel and observations remain borrowed until destroy.
// Begin posts but never waits. Poll performs at most one normal worker progress.
// Errors/cancellation close the owner and drain this receive before returning;
// other Read/receive owners must still drain their own operations before release.
int tq_ucx_receive_begin(tq_ucx *channel, void *data, size_t length, const tq_region *region, double timeout,
                         tq_ucx_frame *frame, tq_ucx_progress *progress,
                         tq_ucx_receive **operation);
int tq_ucx_receive_poll(tq_ucx_receive *operation);
// Uses the normal synchronous wait policy and the original begin deadline.
int tq_ucx_receive_wait(tq_ucx_receive *operation);
// May block on exceptional cancellation; no deadline permits live DMA to escape.
// Return the final status after drain, including cancellation on early destroy.
int tq_ucx_receive_destroy(tq_ucx_receive *operation);
#endif
