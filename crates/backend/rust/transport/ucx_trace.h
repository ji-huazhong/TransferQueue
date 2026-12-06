// SPDX-License-Identifier: Apache-2.0
#ifndef TQ_UCX_TRACE_H
#define TQ_UCX_TRACE_H
#include <stdint.h>
// kind: 0=not posted, 1=callback, 2=immediate upper bound, 3=post error, 4=missing callback.
typedef struct {
    uint64_t start, post_end, completed, actual, kind;
    int status;
} tq_ucx_frame;
typedef struct {
    uint64_t start, end, calls, made, yields, sleeps, sleep_ns, last, max_gap;
    uint64_t call_ns, max_call, max_call_start, max_call_index, max_call_made, last_return;
    uint64_t max_outside, max_outside_start, max_outside_kind;
} tq_ucx_progress;
#endif
