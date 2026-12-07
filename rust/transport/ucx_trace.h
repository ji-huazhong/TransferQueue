// SPDX-License-Identifier: Apache-2.0
#ifndef TQ_UCX_TRACE_H
#define TQ_UCX_TRACE_H
#include <stdint.h>
// Separates the shared-worker mutex wait from the UCX call it protects.
typedef struct { uint64_t start, locked, end; } tq_ucx_call;
// kind: 0=not posted, 1=callback, 2=immediate upper bound, 3=post error, 4=missing callback.
typedef struct {
    uint64_t start, post_end, completed, actual, kind;
    int status;
    tq_ucx_call call;
} tq_ucx_frame;
typedef struct {
    uint64_t start, end, calls, made, yields, sleeps, sleep_ns, last, max_gap;
    uint64_t call_ns, max_call, max_call_start, max_call_index, max_call_made, last_return;
    uint64_t max_outside, max_outside_start, max_outside_kind;
    uint64_t lock_ns, work_ns;
    tq_ucx_call slowest;
} tq_ucx_progress;
#endif
