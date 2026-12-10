// SPDX-License-Identifier: Apache-2.0
// Keep UCX struct layouts in C; Rust owns framing, buffers, and connection lifetimes.
#define _POSIX_C_SOURCE 200809L
#include <ucp/api/ucp.h>
#include <time.h>
#include <stdlib.h>
#include <string.h>
#include <sched.h>
#include <stdint.h>
#include <math.h>
#include <stdatomic.h>
#include <pthread.h>
#include "ucx_trace.h"
#include "ucx_rma.h"
#include "ucx_control.h"

// Explicit memory operations share the worker lock because both paths can
// update transport MR caches. Owners retain failed-unmap references.
typedef struct {
    ucp_context_h handle;
    ucp_worker_h worker;
    pthread_mutex_t worker_lock;
    atomic_size_t references;
    atomic_uint_fast64_t next_tag;
    int tracing, rma;
} tq_context;

// One serialized I/O owner, possibly with several peer endpoints. It is never
// accessed by two RPC threads at once. Independent owners may share a locked
// worker; callbacks publish completion/error only, never mutate owner queues.
struct tq_owner {
    tq_context *context;
    ucp_worker_h worker;
    tq_ucx *channels;
    size_t mapped_regions;
    tq_ucx_read_engine *read_engine;
    _Atomic ucs_status_t error;
};

struct tq_ucx {
    struct tq_owner *owner;
    tq_ucx *next;
    uint64_t receive_tag, send_tag;
    ucp_ep_h endpoint;
    _Atomic ucs_status_t error;
    int tracing;
    int probe_active_poll;
    tq_ucx_progress *progress;
    int rma;
    tq_ucx_receive *receive;
};

// Diagnostic replay only; public client/server construction keeps zero.
void tq_ucx_probe_set_active_poll(tq_ucx *channel, int enabled) {
    channel->probe_active_poll = enabled != 0;
}

static double now(void) {
    struct timespec time;
    clock_gettime(CLOCK_MONOTONIC, &time);
    return (double)time.tv_sec + time.tv_nsec / 1e9;
}
static uint64_t now_ns(void) {
    struct timespec time;
    if (clock_gettime(CLOCK_MONOTONIC, &time) != 0) return 0;
    return (uint64_t)time.tv_sec * 1000000000 + time.tv_nsec;
}
// Callbacks can run inside post or another owner's progress. Acquire/release
// publishes all fields before the owner reads them and frees the UCX request.
typedef struct { uint64_t completed, actual; int status; atomic_int done; } completion;
static void request_init(void *request) {
    completion *c = request;
    c->completed = c->actual = 0; c->status = UCS_INPROGRESS;
    atomic_init(&c->done, 0);
}
static ucs_status_t request_status(void *request) {
    completion *c = request;
    return atomic_load_explicit(&c->done, memory_order_acquire) ? c->status : UCS_INPROGRESS;
}
static void cancel_request(tq_ucx *channel, void *request) {
    tq_context *context = channel->owner->context;
    pthread_mutex_lock(&context->worker_lock);
    if (request_status(request) == UCS_INPROGRESS)
        ucp_request_cancel(context->worker, request);
    pthread_mutex_unlock(&context->worker_lock);
}
static void release_request(tq_ucx *channel, void *request) {
    tq_context *context = channel->owner->context;
    pthread_mutex_lock(&context->worker_lock);
    // UCX initializes extensions only on allocation. Reset after the completing
    // callback has returned, before another owner can reuse this pool entry.
    request_init(request);
    ucp_request_free(request);
    pthread_mutex_unlock(&context->worker_lock);
}
static void send_done(void *request, ucs_status_t status, void *arg) {
    (void)arg;
    completion *c = request;
    c->status = status;
    atomic_store_explicit(&c->done, 1, memory_order_release);
}
static void recv_done(void *request, ucs_status_t status, const ucp_tag_recv_info_t *info, void *arg) {
    completion *c = request;
    c->actual = status == UCS_OK ? info->length : 0;
    send_done(request, status, arg);
}
static void traced_send_done(void *request, ucs_status_t status, void *arg) {
    completion *c = request;
    c->completed = now_ns();
    send_done(request, status, arg);
}
static void traced_recv_done(void *request, ucs_status_t status, const ucp_tag_recv_info_t *info, void *arg) {
    completion *c = request;
    c->completed = now_ns();
    recv_done(request, status, info, arg);
}
// Fixed-size extrema, not a per-poll event stream. The final call and the
// interval after it must be measured even when there is no next poll.
static void outside_progress(tq_ucx_progress *p, uint64_t begin, uint64_t end, uint64_t kind) {
    if (end - begin > p->max_outside) {
        p->max_outside = end - begin;
        p->max_outside_start = begin;
        p->max_outside_kind = kind; // 0=before first, 1=between calls, 2=after last
    }
}
static unsigned progress(tq_ucx *channel) {
    tq_ucx_progress *p = channel->progress;
    tq_context *context = channel->owner->context;
    uint64_t begin = p ? now_ns() : 0;
    // Another owner may already be completing our requests. A poll must not
    // queue behind its worker call before inspecting those atomic completions.
    if (pthread_mutex_trylock(&context->worker_lock) != 0) return 0;
    uint64_t locked = p ? now_ns() : 0;
    unsigned made = ucp_worker_progress(context->worker);
    uint64_t returned = p ? now_ns() : 0;
    pthread_mutex_unlock(&context->worker_lock);
    if (!p) return made;
    uint64_t end = now_ns(), elapsed = end - begin;
    outside_progress(p, p->calls ? p->last_return : p->start, begin, p->calls ? 1 : 0);
    if (p->last && begin - p->last > p->max_gap) p->max_gap = begin - p->last;
    p->last = begin; ++p->calls;
    p->call_ns += elapsed;
    p->lock_ns += locked - begin;
    p->work_ns += returned - locked;
    p->last_return = end;
    if (elapsed > p->max_call) {
        p->max_call = elapsed;
        p->max_call_start = begin;
        p->max_call_index = p->calls;
        p->max_call_made = made;
        p->slowest = (tq_ucx_call){begin, locked, returned};
    }
    if (made) ++p->made;
    return made;
}
static void start_progress(tq_ucx *channel, tq_ucx_progress *p) {
    channel->progress = p;
    if (p) { memset(p, 0, sizeof(*p)); p->start = now_ns(); }
}
static void end_progress(tq_ucx *channel) {
    tq_ucx_progress *p = channel->progress;
    if (p) {
        p->end = now_ns();
        outside_progress(p, p->calls ? p->last_return : p->start, p->end, p->calls ? 2 : 0);
    }
    channel->progress = NULL;
}
// A registration belongs to exactly one context. Rust retains its allocation
// until unmap, and every transfer drains before returning to Rust.
struct tq_region {
    struct tq_owner *owner;
    void *address;
    size_t length;
    ucp_mem_h memh;
};

int tq_ucx_explicit_registration_supported(void) {
#if (UCP_API_MAJOR > 1) || (UCP_API_MINOR >= 13)
    return 1;
#else
    return 0;
#endif
}

int tq_ucx_region_map(tq_ucx *channel, void *address, size_t length, tq_region **region) {
    *region = NULL;
    if (channel->owner->error != UCS_OK) return channel->owner->error;
#if (UCP_API_MAJOR == 1) && (UCP_API_MINOR < 13)
    (void)channel; (void)address; (void)length;
    return UCS_ERR_UNSUPPORTED;
#else
    if (!address || !length || (uintptr_t)address > UINTPTR_MAX - length)
        return UCS_ERR_INVALID_PARAM;
    tq_region *mapped = calloc(1, sizeof(*mapped));
    if (!mapped) return UCS_ERR_NO_MEMORY;
    ucp_mem_map_params_t params;
    memset(&params, 0, sizeof(params));
    params.field_mask = UCP_MEM_MAP_PARAM_FIELD_ADDRESS | UCP_MEM_MAP_PARAM_FIELD_LENGTH |
                        UCP_MEM_MAP_PARAM_FIELD_MEMORY_TYPE | UCP_MEM_MAP_PARAM_FIELD_FLAGS;
    params.address = address;
    params.length = length;
    params.memory_type = UCS_MEMORY_TYPE_HOST;
    // UCX uses on-demand registration where supported, otherwise ordinary
    // registration. Completion/drain still precedes every unmap and release.
    params.flags = UCP_MEM_MAP_NONBLOCK;
    tq_context *context = channel->owner->context;
    pthread_mutex_lock(&context->worker_lock);
    ucs_status_t status = ucp_mem_map(context->handle, &params, &mapped->memh);
    pthread_mutex_unlock(&context->worker_lock);
    if (status != UCS_OK) { free(mapped); return status; }
    mapped->owner = channel->owner; mapped->address = address; mapped->length = length;
    ++channel->owner->mapped_regions;
    *region = mapped;
    return UCS_OK;
#endif
}

int tq_ucx_region_unmap(tq_ucx *channel, tq_region *region) {
    if (!region || region->owner != channel->owner) return UCS_ERR_INVALID_PARAM;
    tq_context *context = channel->owner->context;
    pthread_mutex_lock(&context->worker_lock);
    ucs_status_t status = ucp_mem_unmap(context->handle, region->memh);
    pthread_mutex_unlock(&context->worker_lock);
    if (status == UCS_OK) { --channel->owner->mapped_regions; free(region); }
    return status;
}

static int region_contains(const tq_region *region, const void *data, size_t length) {
    uintptr_t base = (uintptr_t)region->address, pointer = (uintptr_t)data;
    return pointer >= base && pointer - base <= region->length &&
           length <= region->length - (pointer - base);
}

static void *post_datatype(tq_ucx *channel, void *data, size_t count, size_t length,
                           ucp_datatype_t datatype, int receiving,
                           const tq_region *region, tq_ucx_frame *t, unsigned flags) {
    if (t) { memset(t, 0, sizeof(*t)); t->start = now_ns(); }
    ucp_request_param_t params;
    memset(&params, 0, sizeof(params));
    params.op_attr_mask = UCP_OP_ATTR_FIELD_CALLBACK | UCP_OP_ATTR_FIELD_MEMORY_TYPE | flags;
    params.memory_type = UCS_MEMORY_TYPE_HOST;
    params.op_attr_mask |= UCP_OP_ATTR_FIELD_DATATYPE;
    params.datatype = datatype;
    void *request;
    if (region) {
        if (region->owner != channel->owner) {
            request = UCS_STATUS_PTR(UCS_ERR_INVALID_PARAM);
            goto posted;
        }
        if (datatype == ucp_dt_make_iov()) {
            const ucp_dt_iov_t *iov = data;
            for (size_t i = 0; i < count; ++i) {
                if (iov[i].length && !region_contains(region, iov[i].buffer, iov[i].length)) {
                    request = UCS_STATUS_PTR(UCS_ERR_INVALID_PARAM);
                    goto posted;
                }
            }
        } else if (!region_contains(region, data, length)) {
            request = UCS_STATUS_PTR(UCS_ERR_INVALID_PARAM);
            goto posted;
        }
#if (UCP_API_MAJOR > 1) || (UCP_API_MINOR >= 13)
        params.op_attr_mask |= UCP_OP_ATTR_FIELD_MEMH;
        params.memh = region->memh;
#else
        request = UCS_STATUS_PTR(UCS_ERR_UNSUPPORTED);
        goto posted;
#endif
    }
    if (t) t->call.start = now_ns();
    pthread_mutex_lock(&channel->owner->context->worker_lock);
    if (t) t->call.locked = now_ns();
    if (receiving) {
        // Retain a request even for an already matched message so wait_request
        // can validate its actual length. Callback may still run inside post.
        params.op_attr_mask |= UCP_OP_ATTR_FLAG_NO_IMM_CMPL;
        params.cb.recv = channel->tracing ? traced_recv_done : recv_done;
        request = ucp_tag_recv_nbx(channel->owner->worker, data, count, channel->receive_tag, UINT64_MAX, &params);
    } else {
        params.cb.send = channel->tracing ? traced_send_done : send_done;
        request = ucp_tag_send_nbx(channel->endpoint, data, count, channel->send_tag, &params);
    }
    if (t) t->call.end = now_ns();
    pthread_mutex_unlock(&channel->owner->context->worker_lock);
posted:
    if (t) {
        t->post_end = now_ns();
        if (UCS_PTR_IS_ERR(request)) {
            t->completed = t->post_end; t->kind = 3; t->status = UCS_PTR_STATUS(request);
        } else if (!request) {
            // Immediate completion has no callback timestamp: call-return upper bound.
            t->completed = t->post_end; t->kind = 2;
            t->actual = receiving ? 0 : length;
        }
    }
    return request;
}
static void *post(tq_ucx *channel, void *data, size_t length, int receiving,
                  const tq_region *region, tq_ucx_frame *t) {
    return post_datatype(channel, data, length, length, ucp_dt_make_contig(1),
                         receiving, region, t, receiving ? 0 : UCP_OP_ATTR_FLAG_FAST_CMPL);
}
static void peer_error(void *arg, ucp_ep_h endpoint, ucs_status_t status) {
    (void)endpoint;
    tq_ucx *channel = arg;
    channel->error = status;
    ucs_status_t expected = UCS_OK;
    atomic_compare_exchange_strong(&channel->owner->error, &expected, status);
}

static void close_endpoint(tq_ucx *channel) {
    if (channel->endpoint == NULL) return;
    ucp_ep_h endpoint = channel->endpoint;
    channel->endpoint = NULL;
    ucp_request_param_t params;
    memset(&params, 0, sizeof(params));
    params.op_attr_mask = UCP_OP_ATTR_FIELD_FLAGS | UCP_OP_ATTR_FIELD_CALLBACK;
    params.flags = UCP_EP_CLOSE_FLAG_FORCE;
    params.cb.send = send_done;
    pthread_mutex_lock(&channel->owner->context->worker_lock);
    void *request = ucp_ep_close_nbx(endpoint, &params);
    pthread_mutex_unlock(&channel->owner->context->worker_lock);
    if (request != NULL && !UCS_PTR_IS_ERR(request)) {
        while (request_status(request) == UCS_INPROGRESS)
            progress(channel);
        release_request(channel, request);
    }
}

static void fail_owner(tq_ucx *channel, ucs_status_t status) {
    struct tq_owner *owner = channel->owner;
    ucs_status_t expected = UCS_OK;
    atomic_compare_exchange_strong(&owner->error, &expected, status);
    // Failure is an owner boundary. Force-close every peer before draining any
    // mixed-peer Read set; no live DMA may outlast a failed output grant.
    for (tq_ucx *peer = owner->channels; peer; peer = peer->next) {
        if (peer->error == UCS_OK) peer->error = owner->error;
        close_endpoint(peer);
    }
}

void tq_ucx_fail(tq_ucx *channel) {
    fail_owner(channel, channel->error == UCS_OK ? UCS_ERR_CANCELED : channel->error);
}

static ucs_status_t wait_request(tq_ucx *channel, void *request, double timeout, size_t *length, tq_ucx_frame *t) {
    if (UCS_PTR_IS_ERR(request)) return UCS_PTR_STATUS(request);
    if (request == NULL) return UCS_OK;
    double deadline = now() + timeout;
    ucs_status_t status;
    const double spin_until = now() + 0.001;
    while ((status = request_status(request)) == UCS_INPROGRESS) {
        if (now() >= deadline) {
            // A stalled rendezvous send may not cancel until its peer progresses.
            // Force local endpoint teardown before draining the request and its buffer.
            if (length == NULL && channel->endpoint != NULL) {
                channel->error = UCS_ERR_TIMED_OUT;
                close_endpoint(channel);
            }
            // Cancellation must complete before the Rust buffer is released or reused.
            cancel_request(channel, request);
            while (request_status(request) == UCS_INPROGRESS) progress(channel);
            status = request_status(request);
            if (status == UCS_ERR_CANCELED) status = UCS_ERR_TIMED_OUT;
            break;
        }
        unsigned made = progress(channel);
        if (channel->probe_active_poll) continue;
        // Shared-worker progress may belong to another connection. It must
        // not continually renew this request's initial busy-poll interval.
        if (made || request_status(request) != UCS_INPROGRESS) continue;
        if (now() < spin_until) {
            if (channel->progress) ++channel->progress->yields;
            sched_yield();
        } else {
            // Keep short exchanges responsive without burning a core per idle connection.
            struct timespec delay = {0, 50000};
            uint64_t before = channel->progress ? now_ns() : 0;
            nanosleep(&delay, NULL);
            if (channel->progress) { ++channel->progress->sleeps; channel->progress->sleep_ns += now_ns() - before; }
        }
    }
    if (status == UCS_OK && length != NULL) *length = ((completion *)request)->actual;
    if (channel->tracing) {
        completion *c = request;
        if (t) {
            t->completed = c->completed;
            t->actual = c->actual;
            t->status = c->status;
            t->kind = c->completed ? 1 : 4;
        }
    }
    release_request(channel, request);
    return status;
}

void tq_ucx_context_release(tq_context *context) {
    if (atomic_fetch_sub_explicit(&context->references, 1, memory_order_acq_rel) == 1) {
        if (context->worker) ucp_worker_destroy(context->worker);
        ucp_cleanup(context->handle);
        pthread_mutex_destroy(&context->worker_lock);
        free(context);
    }
}

static tq_context *open_context(const char **error, int tracing, int rma, int shared) {
    tq_context *context = calloc(1, sizeof(*context));
    if (!context) { *error = "UCX context allocation failed"; return NULL; }
    if (pthread_mutex_init(&context->worker_lock, NULL) != 0) {
        free(context); *error = "UCX worker mutex initialization failed"; return NULL;
    }
    atomic_init(&context->references, 1);
    atomic_init(&context->next_tag, 0x5451);
    context->tracing = tracing;
    context->rma = rma;
    ucp_config_t *config;
    ucs_status_t status = ucp_config_read(NULL, NULL, &config);
    if (status != UCS_OK) goto fail;
    // Keep payloads on host RC even when UCX_TLS is unset or a config file enables TCP.
    status = ucp_config_modify(config, "TLS", "rc,self");
    // Container routes and subnet masks may not describe the RDMA fabric.
    // Let the protocol handshake check reachability; retain explicit UCX overrides.
    if (status == UCS_OK && getenv("UCX_IB_ROCE_REACHABILITY_MODE") == NULL) {
        status = ucp_config_modify(config, "IB_ROCE_REACHABILITY_MODE", "all");
    }
    if (status != UCS_OK) { ucp_config_release(config); goto fail; }
    ucp_params_t params;
    memset(&params, 0, sizeof(params));
    params.field_mask = UCP_PARAM_FIELD_FEATURES | UCP_PARAM_FIELD_MT_WORKERS_SHARED |
                        UCP_PARAM_FIELD_REQUEST_SIZE | UCP_PARAM_FIELD_REQUEST_INIT;
    params.features = UCP_FEATURE_TAG | (rma ? UCP_FEATURE_RMA : 0);
    params.mt_workers_shared = shared;
    params.request_size = sizeof(completion);
    params.request_init = request_init;
    status = ucp_init(&params, config, &context->handle);
    ucp_config_release(config);
    if (status != UCS_OK) goto fail;
    if (shared) {
        ucp_context_attr_t attr;
        memset(&attr, 0, sizeof(attr));
        attr.field_mask = UCP_ATTR_FIELD_THREAD_MODE;
        status = ucp_context_query(context->handle, &attr);
        if (status != UCS_OK) { ucp_cleanup(context->handle); goto fail; }
        if (attr.thread_mode != UCS_THREAD_MODE_MULTI) {
            // Unsupported sharing is not a backend failure. The caller falls
            // back to an independent context for each serialized owner.
            tq_ucx_context_release(context);
            *error = NULL;
            return NULL;
        }
    }
    return context;
fail:
    *error = ucs_status_string(status);
    pthread_mutex_destroy(&context->worker_lock);
    free(context);
    return NULL;
}

// No worker call may overlap another owner's call, but waits/copies stay outside
// the mutex. SERIALIZED supports thread handoff without requiring UCX MULTI.
static int open_worker(tq_context *context, int shared, const char **error) {
    ucp_worker_params_t params;
    memset(&params, 0, sizeof(params));
    params.field_mask = UCP_WORKER_PARAM_FIELD_THREAD_MODE;
    params.thread_mode = UCS_THREAD_MODE_SERIALIZED;
    ucs_status_t status = ucp_worker_create(context->handle, &params, &context->worker);
    if (status != UCS_OK) { *error = ucs_status_string(status); return 0; }
    if (shared) {
        ucp_worker_attr_t attr;
        memset(&attr, 0, sizeof(attr));
        attr.field_mask = UCP_WORKER_ATTR_FIELD_THREAD_MODE;
        status = ucp_worker_query(context->worker, &attr);
        if (status != UCS_OK || attr.thread_mode == UCS_THREAD_MODE_SINGLE) {
            ucp_worker_destroy(context->worker);
            context->worker = NULL;
            *error = status == UCS_OK ? NULL : ucs_status_string(status);
            return 0;
        }
    }
    return 1;
}

int tq_ucx_shared_worker_open(tq_context *context, const char **error) {
    return open_worker(context, 1, error);
}

tq_ucx *tq_ucx_open_shared(tq_context *context, const char **error) {
    tq_ucx *channel = calloc(1, sizeof(*channel));
    if (!channel) { *error = "UCX allocation failed"; return NULL; }
    channel->owner = calloc(1, sizeof(*channel->owner));
    if (!channel->owner) { free(channel); *error = "UCX owner allocation failed"; return NULL; }
    channel->owner->channels = channel;
    channel->owner->context = context;
    channel->owner->worker = context->worker;
    atomic_init(&channel->owner->error, UCS_OK);
    atomic_init(&channel->error, UCS_OK);
    channel->receive_tag = channel->send_tag = atomic_fetch_add_explicit(&context->next_tag, 1, memory_order_relaxed);
    channel->tracing = context->tracing;
    channel->rma = context->rma;
    atomic_fetch_add_explicit(&context->references, 1, memory_order_relaxed);
    return channel;
}

static tq_ucx *open_features(const char **error, int tracing, int rma) {
    tq_context *context = open_context(error, tracing, rma, 0);
    if (!context) return NULL;
    tq_ucx *channel = open_worker(context, 0, error) ? tq_ucx_open_shared(context, error) : NULL;
    tq_ucx_context_release(context);
    return channel;
}

// Same serialized owner only. The caller retains every channel, registration
// and remote key through completion. A peer adds no context or worker.
tq_ucx *tq_ucx_open_peer(tq_ucx *existing, const char **error) {
    if (!existing || existing->owner->error != UCS_OK || existing->error != UCS_OK) {
        *error = "UCX owner is unavailable"; return NULL;
    }
    struct tq_owner *owner = existing->owner;
    tq_ucx *peer = calloc(1, sizeof(*peer));
    if (!peer) { *error = "UCX peer allocation failed"; return NULL; }
    peer->owner = owner;
    atomic_init(&peer->error, UCS_OK);
    peer->receive_tag = atomic_fetch_add_explicit(&owner->context->next_tag, 1, memory_order_relaxed);
    peer->send_tag = 0x5451; // Updated by bootstrap before endpoint creation.
    peer->tracing = existing->tracing;
    peer->rma = existing->rma;
    peer->next = owner->channels;
    owner->channels = peer;
    return peer;
}

uint64_t tq_ucx_receive_tag(tq_ucx *channel) { return channel->receive_tag; }

int tq_ucx_set_send_tag(tq_ucx *channel, uint64_t tag) {
    if (!channel || !tag || channel->endpoint) return UCS_ERR_INVALID_PARAM;
    channel->send_tag = tag;
    return UCS_OK;
}

tq_ucx *tq_ucx_open(const char **error, int tracing) {
    return open_features(error, tracing, 0);
}

int tq_ucx_rma_supported(void) {
#if (UCP_API_MAJOR > 1) || (UCP_API_MINOR >= 23)
    unsigned major, minor, release;
    ucp_get_version(&major, &minor, &release);
    return major > 1 || (major == 1 && minor >= 23);
#else
    return 0;
#endif
}

tq_context *tq_ucx_shared_context_open(const char **error, int tracing) {
    if (!tq_ucx_rma_supported()) {
        *error = "direct RMA requires UCX >= 1.23 with peer-error GET support";
        return NULL;
    }
    return open_context(error, tracing, 1, 1);
}

const void *tq_ucx_context_identity(tq_ucx *channel) { return channel->owner->context; }
const void *tq_ucx_worker_identity(tq_ucx *channel) { return channel->owner->worker; }

tq_ucx *tq_ucx_open_rma(const char **error, int tracing) {
    if (!tq_ucx_rma_supported()) {
        *error = "direct RMA requires UCX >= 1.23 with peer-error GET support";
        return NULL;
    }
    return open_features(error, tracing, 1);
}

int tq_ucx_address(tq_ucx *channel, void **address, size_t *length, tq_ucx_call *t) {
    if (t) t->start = now_ns();
    pthread_mutex_lock(&channel->owner->context->worker_lock);
    if (t) t->locked = now_ns();
    int status = ucp_worker_get_address(channel->owner->worker, (ucp_address_t **)address, length);
    if (t) t->end = now_ns();
    pthread_mutex_unlock(&channel->owner->context->worker_lock);
    return status;
}
void tq_ucx_release_address(tq_ucx *channel, void *address) {
    pthread_mutex_lock(&channel->owner->context->worker_lock);
    ucp_worker_release_address(channel->owner->worker, address);
    pthread_mutex_unlock(&channel->owner->context->worker_lock);
}
int tq_ucx_connect(tq_ucx *channel, const void *address, tq_ucx_call *t) {
    if (channel->owner->error != UCS_OK) return channel->owner->error;
    ucp_ep_params_t params;
    memset(&params, 0, sizeof(params));
    params.field_mask = UCP_EP_PARAM_FIELD_REMOTE_ADDRESS | UCP_EP_PARAM_FIELD_ERR_HANDLER | UCP_EP_PARAM_FIELD_ERR_HANDLING_MODE;
    params.address = address;
    params.err_mode = UCP_ERR_HANDLING_MODE_PEER;
    params.err_handler.cb = peer_error;
    params.err_handler.arg = channel;
    if (t) t->start = now_ns();
    pthread_mutex_lock(&channel->owner->context->worker_lock);
    if (t) t->locked = now_ns();
    int status = ucp_ep_create(channel->owner->worker, &params, &channel->endpoint);
    if (t) t->end = now_ns();
    pthread_mutex_unlock(&channel->owner->context->worker_lock);
    return status;
}
int tq_ucx_flush(tq_ucx *channel, double timeout) {
    if (!isfinite(timeout) || timeout <= 0) return UCS_ERR_INVALID_PARAM;
    if (channel->owner->error != UCS_OK) return channel->owner->error;
    if (channel->error != UCS_OK) return channel->error;
    if (!channel->endpoint) return UCS_ERR_NOT_CONNECTED;
    ucp_request_param_t params;
    memset(&params, 0, sizeof(params));
    params.op_attr_mask = UCP_OP_ATTR_FIELD_CALLBACK;
    params.cb.send = send_done;
    pthread_mutex_lock(&channel->owner->context->worker_lock);
    void *request = ucp_ep_flush_nbx(channel->endpoint, &params);
    pthread_mutex_unlock(&channel->owner->context->worker_lock);
    // Flush also waits for live lanes still completing wireup. A readiness
    // ping alone only confirms the lane used by its control messages.
    return wait_request(channel, request, timeout, NULL, NULL);
}
int tq_ucx_send(tq_ucx *channel, const void *data, size_t length, double timeout,
                tq_ucx_frame *t, tq_ucx_progress *p) {
    if (channel->owner->error != UCS_OK) return channel->owner->error;
    if (channel->error != UCS_OK) return channel->error;
    start_progress(channel, p);
    int status = wait_request(channel, post(channel, (void *)data, length, 0, NULL, t), timeout, NULL, t);
    if (t && t->status == UCS_OK && t->kind != 4) t->actual = length;
    end_progress(channel);
    return status;
}
int tq_ucx_recv(tq_ucx *channel, void *data, size_t length, double timeout,
                tq_ucx_frame *t, tq_ucx_progress *p) {
    if (channel->receive) return UCS_ERR_BUSY;
    if (channel->owner->error != UCS_OK) return channel->owner->error;
    if (channel->error != UCS_OK) return channel->error;
    start_progress(channel, p);
    size_t received = 0;
    ucs_status_t status = wait_request(channel, post(channel, data, length, 1, NULL, t), timeout, &received, t);
    end_progress(channel);
    if (status == UCS_OK && received != length) return UCS_ERR_MESSAGE_TRUNCATED;
    return status;
}

struct tq_ucx_receive {
    tq_ucx *channel;
    void *request;
    size_t length;
    double deadline;
    tq_ucx_frame *frame;
    tq_ucx_progress *observation;
    ucs_status_t status;
};

// Both polling and blocking reception use the same exact-length validation
// and native request cleanup; terminal polls pass a zero wait budget.
static void finish_receive(tq_ucx_receive *operation, double timeout) {
    size_t received = 0;
    operation->status = wait_request(operation->channel, operation->request, timeout,
                                     &received, operation->frame);
    operation->request = NULL;
    if (operation->status == UCS_OK && received != operation->length)
        operation->status = UCS_ERR_MESSAGE_TRUNCATED;
    if (operation->status != UCS_OK) fail_owner(operation->channel, operation->status);
}

static void abort_receive(tq_ucx_receive *operation, ucs_status_t error) {
    fail_owner(operation->channel, error);
    cancel_request(operation->channel, operation->request);
    while (request_status(operation->request) == UCS_INPROGRESS)
        progress(operation->channel);
    finish_receive(operation, 0);
    operation->status = error;
}

int tq_ucx_receive_begin(tq_ucx *channel, void *data, size_t length, const tq_region *region, double timeout,
                         tq_ucx_frame *frame, tq_ucx_progress *observation,
                         tq_ucx_receive **output) {
    if (!output) return UCS_ERR_INVALID_PARAM;
    *output = NULL;
    if (!channel || (!data && length) || (uintptr_t)data > UINTPTR_MAX - length ||
        !isfinite(timeout) || timeout <= 0) return UCS_ERR_INVALID_PARAM;
    if (channel->owner->error != UCS_OK) return channel->owner->error;
    if (channel->error != UCS_OK) return channel->error;
    if (channel->receive) return UCS_ERR_BUSY;
    tq_ucx_receive *operation = calloc(1, sizeof(*operation));
    if (!operation) return UCS_ERR_NO_MEMORY;
    operation->channel = channel; operation->length = length;
    operation->deadline = now() + timeout; operation->frame = frame;
    operation->observation = observation; operation->status = UCS_INPROGRESS;
    if (observation) { memset(observation, 0, sizeof(*observation)); observation->start = now_ns(); }
    operation->request = post(channel, data, length, 1, region, frame);
    if (UCS_PTR_IS_ERR(operation->request)) {
        int status = UCS_PTR_STATUS(operation->request);
        free(operation); return status;
    }
    // post requests NO_IMM_CMPL, including for an empty or already matched TAG.
    // A NULL result would make exact receive-length validation impossible.
    if (!operation->request) {
        free(operation); fail_owner(channel, UCS_ERR_IO_ERROR); return UCS_ERR_IO_ERROR;
    }
    channel->receive = operation;
    *output = operation;
    return UCS_OK;
}

int tq_ucx_receive_poll(tq_ucx_receive *operation) {
    if (!operation) return UCS_ERR_INVALID_PARAM;
    if (operation->status != UCS_INPROGRESS) return operation->status;
    tq_ucx *channel = operation->channel;
    tq_ucx_progress *previous = channel->progress;
    channel->progress = operation->observation;
    ucs_status_t error = channel->owner->error != UCS_OK ? channel->owner->error : channel->error;
    if (error != UCS_OK) abort_receive(operation, error);
    else if (request_status(operation->request) != UCS_INPROGRESS) finish_receive(operation, 0);
    else if (now() >= operation->deadline) abort_receive(operation, UCS_ERR_TIMED_OUT);
    else {
        progress(channel);
        error = channel->owner->error != UCS_OK ? channel->owner->error : channel->error;
        if (error != UCS_OK) abort_receive(operation, error);
        else if (request_status(operation->request) != UCS_INPROGRESS) finish_receive(operation, 0);
    }
    if (operation->status != UCS_INPROGRESS && operation->observation) {
        tq_ucx_progress *p = operation->observation;
        p->end = now_ns();
        outside_progress(p, p->calls ? p->last_return : p->start, p->end, p->calls ? 2 : 0);
    }
    channel->progress = previous;
    return operation->status;
}

int tq_ucx_receive_wait(tq_ucx_receive *operation) {
    if (!operation) return UCS_ERR_INVALID_PARAM;
    if (operation->status != UCS_INPROGRESS) return operation->status;
    tq_ucx *channel = operation->channel;
    tq_ucx_progress *previous = channel->progress;
    channel->progress = operation->observation;
    ucs_status_t error = channel->owner->error != UCS_OK ? channel->owner->error : channel->error;
    if (error != UCS_OK) abort_receive(operation, error);
    else finish_receive(operation, operation->deadline - now());
    if (operation->observation) {
        tq_ucx_progress *p = operation->observation;
        p->end = now_ns();
        outside_progress(p, p->calls ? p->last_return : p->start, p->end, p->calls ? 2 : 0);
    }
    channel->progress = previous;
    return operation->status;
}

int tq_ucx_receive_destroy(tq_ucx_receive *operation) {
    if (!operation) return UCS_ERR_INVALID_PARAM;
    tq_ucx *channel = operation->channel;
    if (operation->status == UCS_INPROGRESS) {
        tq_ucx_progress *previous = channel->progress;
        channel->progress = operation->observation;
        abort_receive(operation, UCS_ERR_CANCELED);
        if (operation->observation) {
            tq_ucx_progress *p = operation->observation;
            p->end = now_ns();
            outside_progress(p, p->calls ? p->last_return : p->start, p->end, p->calls ? 2 : 0);
        }
        channel->progress = previous;
    }
    channel->receive = NULL;
    int status = operation->status;
    free(operation);
    return status;
}

typedef struct {
    void *data;
    size_t length;
    const tq_region *region;
} tq_buffer;

static int transfer_frames(tq_ucx *channel, const tq_buffer *buffers, size_t count,
                           double timeout, int receiving, tq_ucx_frame *traces,
                           tq_ucx_progress *p, const size_t *iov_counts) {
    if (receiving && channel->receive) return UCS_ERR_BUSY;
    if (channel->owner->error != UCS_OK) return channel->owner->error;
    if (channel->error != UCS_OK) return channel->error;
    void **requests = calloc(count, sizeof(*requests));
    if (requests == NULL) return UCS_ERR_NO_MEMORY;
    start_progress(channel, p);
    ucs_status_t status = UCS_OK;
    double deadline = now() + timeout;
    size_t posted = 0;
    for (; posted < count; ++posted) {
        const tq_buffer *buffer = &buffers[posted];
        // Prefer local completion for transient metadata so UCX can avoid its
        // registration. Payloads retain throughput-oriented protocol selection.
        unsigned flags = !receiving && posted == 0 && !buffer->region ? UCP_OP_ATTR_FLAG_FAST_CMPL : 0;
        void *request = post_datatype(channel, buffer->data,
                                      iov_counts ? iov_counts[posted] : buffer->length,
                                      buffer->length,
                                      iov_counts ? ucp_dt_make_iov() : ucp_dt_make_contig(1),
                                      receiving, buffer->region, traces ? &traces[posted] : NULL, flags);
        if (UCS_PTR_IS_ERR(request)) {
            status = UCS_PTR_STATUS(request);
            break;
        }
        requests[posted] = request;
    }
    if (status == UCS_OK) {
        for (size_t i = 0; i < posted; ++i) {
            size_t received = 0;
            status = wait_request(channel, requests[i], deadline - now(),
                                  receiving ? &received : NULL, traces ? &traces[i] : NULL);
            if (traces && !receiving && traces[i].status == UCS_OK && traces[i].kind != 4)
                traces[i].actual = buffers[i].length;
            requests[i] = NULL;
            if (status == UCS_OK && receiving && received != buffers[i].length)
                status = UCS_ERR_MESSAGE_TRUNCATED;
            if (status != UCS_OK) break;
        }
    }
    if (status != UCS_OK && !receiving) {
        channel->error = status;
        close_endpoint(channel);
    }
    // All submitted operations must finish before Rust can release any buffer.
    // Cancel the remaining requests together, then drain and free each one.
    for (size_t i = 0; i < posted; ++i) {
        if (requests[i] != NULL) cancel_request(channel, requests[i]);
    }
    for (size_t i = 0; i < posted; ++i) {
        if (requests[i] != NULL) {
            wait_request(channel, requests[i], timeout, NULL, traces ? &traces[i] : NULL);
            if (traces && !receiving && traces[i].status == UCS_OK && traces[i].kind != 4)
                traces[i].actual = buffers[i].length;
        }
    }
    end_progress(channel);
    free(requests);
    return status;
}

int tq_ucx_sendv(tq_ucx *channel, const tq_buffer *buffers, size_t count, double timeout, tq_ucx_frame *traces, tq_ucx_progress *p) {
    return transfer_frames(channel, buffers, count, timeout, 0, traces, p, NULL);
}
int tq_ucx_recvv(tq_ucx *channel, const tq_buffer *buffers, size_t count, double timeout, tq_ucx_frame *traces, tq_ucx_progress *p) {
    return transfer_frames(channel, buffers, count, timeout, 1, traces, p, NULL);
}

typedef struct { const tq_buffer *pieces; size_t count; } tq_scatter_frame;

// One wire message per frame, with multiple disjoint destination pieces.
// All descriptors and backing allocations remain live until transfer_frames
// completes or cancels/drains every posted receive. UCX layouts stay in C.
int tq_ucx_recv_scatter(tq_ucx *channel, const tq_scatter_frame *frames, size_t count,
                       double timeout, tq_ucx_frame *traces, tq_ucx_progress *p) {
    if (!count || !frames) return UCS_ERR_INVALID_PARAM;
    tq_buffer *buffers = calloc(count, sizeof(*buffers));
    size_t *counts = calloc(count, sizeof(*counts));
    ucs_status_t status = UCS_ERR_NO_MEMORY;
    if (!buffers || !counts) goto cleanup;
    for (size_t i = 0; i < count; ++i) {
        const tq_scatter_frame *frame = &frames[i];
        status = UCS_ERR_INVALID_PARAM;
        if (!frame->count || !frame->pieces) goto cleanup;
        ucp_dt_iov_t *iov = calloc(frame->count, sizeof(*iov));
        status = UCS_ERR_NO_MEMORY;
        if (!iov) goto cleanup;
        buffers[i].data = iov;
        buffers[i].region = frame->pieces[0].region;
        counts[i] = frame->count;
        for (size_t j = 0; j < frame->count; ++j) {
            const tq_buffer *piece = &frame->pieces[j];
            status = UCS_ERR_INVALID_PARAM;
            if (piece->region != buffers[i].region ||
                piece->length > SIZE_MAX - buffers[i].length) goto cleanup;
            iov[j].buffer = piece->data; iov[j].length = piece->length;
            buffers[i].length += piece->length;
        }
    }
    status = transfer_frames(channel, buffers, count, timeout, 1, traces, p, counts);
cleanup:
    if (buffers) for (size_t i = 0; i < count; ++i) free(buffers[i].data);
    free(buffers); free(counts);
    return status;
}
int tq_ucx_timeout(int status) { return status == UCS_ERR_TIMED_OUT; }
const char *tq_ucx_error(int status) { return ucs_status_string((ucs_status_t)status); }
void tq_ucx_close(tq_ucx *channel) {
    close_endpoint(channel);
    struct tq_owner *owner = channel->owner;
    tq_ucx **link = &owner->channels;
    while (*link != channel) link = &(*link)->next;
    *link = channel->next;
    free(channel);
    if (owner->channels) return;
    // Unmap failure retains both allocation and registration context. Normal
    // owners release only after their last endpoint channel has gone away.
    if (!owner->mapped_regions) { tq_ucx_context_release(owner->context); free(owner); }
}

// Direct host reads. These synchronous primitives do not own the source lease
// or final output; Rust must retain both until all operations are drained.
struct tq_remote_region {
    tq_ucx *channel;
    ucp_rkey_h key;
    uint64_t address;
    size_t length;
};

int tq_ucx_region_pack(tq_ucx *channel, tq_region *region, void **key, size_t *length) {
    if (!key || !length) return UCS_ERR_INVALID_PARAM;
    *key = NULL; *length = 0;
    if (!channel || !region || region->owner != channel->owner) return UCS_ERR_INVALID_PARAM;
    if (!channel->rma) return UCS_ERR_UNSUPPORTED;
    tq_context *context = channel->owner->context;
    pthread_mutex_lock(&context->worker_lock);
    ucs_status_t status = ucp_rkey_pack(context->handle, region->memh, key, length);
    pthread_mutex_unlock(&context->worker_lock);
    return status;
}

void tq_ucx_key_release(void *key) { if (key) ucp_rkey_buffer_release(key); }

int tq_ucx_remote_unpack(tq_ucx *channel, const void *key, uint64_t address,
                         size_t length, tq_remote_region **remote) {
    if (!remote) return UCS_ERR_INVALID_PARAM;
    *remote = NULL;
    if (!channel || !key || !length || address > UINT64_MAX - length)
        return UCS_ERR_INVALID_PARAM;
    if (!channel->rma) return UCS_ERR_UNSUPPORTED;
    if (channel->owner->error != UCS_OK) return channel->owner->error;
    if (channel->error != UCS_OK) return channel->error;
    if (!channel->endpoint) return UCS_ERR_NOT_CONNECTED;
    tq_remote_region *value = calloc(1, sizeof(*value));
    if (!value) return UCS_ERR_NO_MEMORY;
    pthread_mutex_lock(&channel->owner->context->worker_lock);
    ucs_status_t status = ucp_ep_rkey_unpack(channel->endpoint, key, &value->key);
    pthread_mutex_unlock(&channel->owner->context->worker_lock);
    if (status != UCS_OK) { free(value); return status; }
    value->channel = channel; value->address = address; value->length = length;
    *remote = value;
    return UCS_OK;
}

void tq_ucx_remote_release(tq_remote_region *remote) {
    if (!remote) return;
    pthread_mutex_lock(&remote->channel->owner->context->worker_lock);
    ucp_rkey_destroy(remote->key);
    pthread_mutex_unlock(&remote->channel->owner->context->worker_lock);
    free(remote);
}

#if (UCP_API_MAJOR > 1) || (UCP_API_MINOR >= 23)
typedef struct { uintptr_t begin, end; } target_range;
static int compare_target(const void *a, const void *b) {
    const target_range *x = a, *y = b;
    return (x->begin > y->begin) - (x->begin < y->begin);
}

static ucs_status_t validate_reads(tq_ucx *channel, const tq_ucx_read *reads,
                                   size_t count, size_t max_bytes, target_range **validated) {
    *validated = NULL;
    if (!count) return UCS_OK;
    if (count > SIZE_MAX / sizeof(target_range)) return UCS_ERR_INVALID_PARAM;
    target_range *ranges = malloc(count * sizeof(*ranges));
    if (!ranges) return UCS_ERR_NO_MEMORY;
    ucs_status_t status = UCS_ERR_INVALID_PARAM;
    size_t total = 0;
    for (size_t i = 0; i < count; ++i) {
        const tq_ucx_read *r = &reads[i];
        uintptr_t start = (uintptr_t)r->target;
        if (!r->length || r->length > max_bytes || !r->local || !r->remote ||
            r->local->owner != channel->owner || r->remote->channel->owner != channel->owner ||
            !r->remote->channel->endpoint ||
            !region_contains(r->local, r->target, r->length) ||
            r->source_offset > r->remote->length ||
            r->length > r->remote->length - r->source_offset ||
            start > UINTPTR_MAX - r->length || total > SIZE_MAX - r->length)
            goto done;
        total += r->length;
        ranges[i] = (target_range){start, start + r->length};
    }
    qsort(ranges, count, sizeof(*ranges), compare_target);
    for (size_t i = 1; i < count; ++i)
        if (ranges[i-1].end > ranges[i].begin) goto done;
    status = UCS_OK;
    *validated = ranges;
    ranges = NULL;
done:
    free(ranges);
    return status;
}

// Slots belong to one RPC owner. Completion callbacks touch only the atomic
// request extension, so a shared worker may progress them from another thread.
typedef struct rma_slot rma_slot;
typedef struct {
    tq_ucx *channel;
    size_t head, tail, remaining, active, bytes;
} rma_lane;
typedef struct {
    rma_lane *lanes;
    size_t *next;
    size_t count, live, cursor;
} rma_schedule;
struct rma_slot {
    void *request;
    size_t index;
    rma_lane *lane;
    tq_ucx_read_batch *batch;
    rma_slot *next;
};

static void free_schedule(rma_schedule *schedule) {
    free(schedule->lanes);
    free(schedule->next);
}

// Each peer retains input order; independent peers may advance separately.
// All destinations have already been checked for overlap before this runs.
static ucs_status_t plan_schedule(tq_ucx *channel, const tq_ucx_read *reads,
                                  size_t count, rma_schedule *schedule) {
    size_t capacity = 0;
    for (tq_ucx *peer = channel->owner->channels; peer; peer = peer->next) ++capacity;
    if (capacity > SIZE_MAX / sizeof(rma_lane) || count > SIZE_MAX / sizeof(size_t))
        return UCS_ERR_INVALID_PARAM;
    schedule->lanes = calloc(capacity, sizeof(*schedule->lanes));
    schedule->next = malloc(count * sizeof(*schedule->next));
    if (!schedule->lanes || !schedule->next) {
        free_schedule(schedule);
        return UCS_ERR_NO_MEMORY;
    }
    for (size_t i = 0; i < count; ++i) {
        size_t n = 0;
        while (n < schedule->count && schedule->lanes[n].channel != reads[i].remote->channel) ++n;
        if (n == capacity) { free_schedule(schedule); return UCS_ERR_INVALID_PARAM; }
        rma_lane *lane = &schedule->lanes[n];
        if (n == schedule->count) {
            lane->channel = reads[i].remote->channel;
            lane->head = lane->tail = SIZE_MAX;
            ++schedule->count;
        }
        schedule->next[i] = SIZE_MAX;
        if (lane->head == SIZE_MAX) lane->head = i;
        else schedule->next[lane->tail] = i;
        lane->tail = i;
        ++lane->remaining;
    }
    schedule->live = schedule->count;
    return UCS_OK;
}

static rma_lane *take_read(rma_schedule *schedule, const tq_ucx_read *reads,
                           size_t max_operations, size_t max_bytes, size_t available,
                           size_t *index) {
    if (!schedule->live) return NULL;
    size_t operations = max_operations / schedule->live + (max_operations % schedule->live != 0);
    size_t quota = max_bytes / schedule->live + (max_bytes % schedule->live != 0);
    for (size_t visited = 0; visited < schedule->count; ++visited) {
        rma_lane *lane = &schedule->lanes[schedule->cursor];
        schedule->cursor = (schedule->cursor + 1) % schedule->count;
        if (lane->head == SIZE_MAX || lane->active >= operations) continue;
        size_t length = reads[lane->head].length;
        if (length > available) continue;
        // A legal operation may be larger than a peer's fair byte share. Let
        // it run alone for that peer, still within the unchanged global bound.
        if (lane->active && (lane->bytes >= quota || length > quota - lane->bytes)) continue;
        *index = lane->head;
        lane->head = schedule->next[*index];
        return lane;
    }
    return NULL;
}

static void completed_lane(rma_schedule *schedule, rma_lane *lane) {
    // A finished peer returns its share to peers that still have queued or
    // in-flight work. No local/remote classification or hardware tuning here.
    if (--lane->remaining == 0) --schedule->live;
}

static void *post_read(tq_ucx *channel, const tq_ucx_read *read, tq_ucx_frame *trace) {
    ucp_request_param_t params;
    memset(&params, 0, sizeof(params));
    params.op_attr_mask = UCP_OP_ATTR_FIELD_CALLBACK | UCP_OP_ATTR_FIELD_MEMH;
    params.cb.send = channel->tracing ? traced_send_done : send_done;
    params.memh = read->local->memh;
    if (trace) trace->start = now_ns();
    pthread_mutex_lock(&channel->owner->context->worker_lock);
    void *request = ucp_get_nbx(read->remote->channel->endpoint, read->target, read->length,
                               read->remote->address + read->source_offset,
                               read->remote->key, &params);
    pthread_mutex_unlock(&channel->owner->context->worker_lock);
    if (trace) {
        trace->post_end = now_ns();
        if (UCS_PTR_IS_ERR(request)) {
            trace->kind = 3; trace->status = UCS_PTR_STATUS(request);
            trace->completed = trace->post_end;
        } else if (!request) {
            trace->kind = 2; trace->completed = trace->post_end;
            trace->actual = read->length;
        }
    }
    return request;
}

static void release_read(tq_ucx *channel, void *request, size_t length,
                          ucs_status_t status, tq_ucx_frame *trace) {
    if (channel->tracing) {
        completion *c = request;
        if (trace) {
            trace->completed = c->completed;
            trace->kind = c->completed ? 1 : 4;
        }
    } else if (trace) {
        trace->kind = 4; // polling observes completion, without a callback timestamp
    }
    if (trace) { trace->actual = status == UCS_OK ? length : 0; trace->status = status; }
    release_request(channel, request);
}
#endif

#if (UCP_API_MAJOR > 1) || (UCP_API_MINOR >= 23)
struct tq_ucx_read_batch {
    tq_ucx_read_engine *engine;
    tq_ucx_read_batch *next;
    const tq_ucx_read *reads; // Immutable borrow, retained until release.
    size_t count, active, bytes;
    target_range *ranges;
    rma_schedule schedule;
    tq_ucx_frame *traces;
    tq_ucx_read_stats stats;
    double deadline;
    ucs_status_t status;
};
struct tq_ucx_read_engine {
    tq_ucx *channel;
    tq_ucx_read_batch *batches, *cursor;
    size_t max_batches, max_operations, max_bytes, max_reads;
    size_t count, live, planned, active, bytes;
    rma_slot *slots, *free_slots;
    tq_ucx_read_stats stats;
    tq_ucx_progress *observation;
    ucs_status_t error;
};

static int overlapping(const target_range *a, size_t na,
                       const target_range *b, size_t nb) {
    size_t i = 0, j = 0;
    while (i < na && j < nb) {
        if (a[i].end <= b[j].begin) ++i;
        else if (b[j].end <= a[i].begin) ++j;
        else return 1;
    }
    return 0;
}

static void batch_complete(tq_ucx_read_batch *batch) {
    if (batch->stats.completed == batch->count && batch->status == UCS_INPROGRESS) {
        batch->status = UCS_OK;
        --batch->engine->live;
    }
}

static void retire_read(tq_ucx_read_engine *engine, rma_slot *entry, ucs_status_t status) {
    tq_ucx_read_batch *batch = entry->batch;
    size_t index = entry->index, length = batch->reads[index].length;
    release_read(engine->channel, entry->request, length, status,
                 batch->traces ? &batch->traces[index] : NULL);
    entry->request = NULL;
    --engine->active; engine->bytes -= length;
    --batch->active; batch->bytes -= length;
    --entry->lane->active; entry->lane->bytes -= length;
    if (status == UCS_OK) {
        completed_lane(&batch->schedule, entry->lane);
        ++batch->stats.completed; batch->stats.completed_bytes += length;
        ++engine->stats.completed; engine->stats.completed_bytes += length;
        batch_complete(batch);
    }
    entry->next = engine->free_slots; engine->free_slots = entry;
}

// Failure/cancellation is deliberately an owner boundary. The exceptional
// drain may block on UCX; it never returns borrowed memory while DMA is live.
static int abort_reads(tq_ucx_read_engine *engine, ucs_status_t status) {
    if (engine->error != UCS_OK) return engine->error;
    engine->error = status;
    for (tq_ucx_read_batch *b = engine->batches; b; b = b->next) {
        if (b->status == UCS_INPROGRESS) b->status = status;
    }
    engine->live = 0;
    fail_owner(engine->channel, status);
    for (size_t i = 0; i < engine->max_operations; ++i) {
        rma_slot *entry = &engine->slots[i];
        if (!entry->request) continue;
        ucs_status_t completed;
        while ((completed = request_status(entry->request)) == UCS_INPROGRESS)
            progress(engine->channel);
        retire_read(engine, entry, completed);
    }
    return status;
}
#endif

int tq_ucx_read_engine_create(tq_ucx *channel, size_t max_batches,
                              size_t max_operations, size_t max_bytes,
                              size_t max_reads, tq_ucx_progress *observation,
                              tq_ucx_read_engine **output) {
    if (!output) return UCS_ERR_INVALID_PARAM;
    *output = NULL;
    if (!channel || !channel->rma) return UCS_ERR_UNSUPPORTED;
#if (UCP_API_MAJOR == 1) && (UCP_API_MINOR < 23)
    (void)max_batches; (void)max_operations; (void)max_bytes;
    (void)max_reads; (void)observation;
    return UCS_ERR_UNSUPPORTED;
#else
    if (!max_batches || !max_operations || !max_bytes || !max_reads ||
        max_operations > SIZE_MAX / sizeof(rma_slot)) return UCS_ERR_INVALID_PARAM;
    if (channel->owner->error != UCS_OK) return channel->owner->error;
    if (channel->error != UCS_OK) return channel->error;
    if (!channel->endpoint) return UCS_ERR_NOT_CONNECTED;
    if (channel->owner->read_engine) return UCS_ERR_BUSY;
    tq_ucx_read_engine *engine = calloc(1, sizeof(*engine));
    if (!engine) return UCS_ERR_NO_MEMORY;
    engine->slots = calloc(max_operations, sizeof(*engine->slots));
    if (!engine->slots) { free(engine); return UCS_ERR_NO_MEMORY; }
    engine->channel = channel;
    engine->max_batches = max_batches; engine->max_operations = max_operations;
    engine->max_bytes = max_bytes; engine->max_reads = max_reads;
    engine->observation = observation;
    if (observation) { memset(observation, 0, sizeof(*observation)); observation->start = now_ns(); }
    for (size_t i = 0; i < max_operations; ++i) {
        engine->slots[i].next = i+1 < max_operations ? &engine->slots[i+1] : NULL;
    }
    engine->free_slots = engine->slots;
    channel->owner->read_engine = engine;
    *output = engine;
    return UCS_OK;
#endif
}

int tq_ucx_read_begin(tq_ucx_read_engine *engine, const tq_ucx_read *reads,
                      size_t count, double timeout, tq_ucx_frame *traces,
                      tq_ucx_read_batch **output) {
    if (!output) return UCS_ERR_INVALID_PARAM;
    *output = NULL;
#if (UCP_API_MAJOR == 1) && (UCP_API_MINOR < 23)
    (void)engine; (void)reads; (void)count; (void)timeout; (void)traces;
    return UCS_ERR_UNSUPPORTED;
#else
    if (!engine || (!reads && count) || !isfinite(timeout) || timeout <= 0 ||
        (traces && count > SIZE_MAX / sizeof(*traces))) return UCS_ERR_INVALID_PARAM;
    if (engine->error != UCS_OK) return engine->error;
    if (engine->channel->owner->error != UCS_OK) return engine->channel->owner->error;
    if (engine->count == engine->max_batches || count > engine->max_reads - engine->planned)
        return UCS_ERR_NO_RESOURCE;
    tq_ucx_read_batch *batch = calloc(1, sizeof(*batch));
    if (!batch) return UCS_ERR_NO_MEMORY;
    ucs_status_t status = validate_reads(engine->channel, reads, count, engine->max_bytes, &batch->ranges);
    if (status != UCS_OK) { free(batch); return status; }
    for (tq_ucx_read_batch *b = engine->batches; b; b = b->next) {
        if (overlapping(batch->ranges, count, b->ranges, b->count)) {
            free(batch->ranges); free(batch); return UCS_ERR_INVALID_PARAM;
        }
    }
    if (count) {
        status = plan_schedule(engine->channel, reads, count, &batch->schedule);
        if (status != UCS_OK) { free(batch->ranges); free(batch); return status; }
    }
    batch->engine = engine; batch->reads = reads; batch->count = count;
    batch->traces = traces; batch->deadline = now() + timeout;
    batch->status = count ? UCS_INPROGRESS : UCS_OK;
    if (traces) memset(traces, 0, count * sizeof(*traces));
    batch->next = engine->batches; engine->batches = batch;
    if (!engine->cursor) engine->cursor = batch;
    ++engine->count; engine->planned += count;
    if (count) ++engine->live;
    *output = batch;
    return UCS_OK; // Begin validates/reserves only; DMA starts in poll.
#endif
}

int tq_ucx_read_poll(tq_ucx_read_engine *engine) {
#if (UCP_API_MAJOR == 1) && (UCP_API_MINOR < 23)
    (void)engine; return UCS_ERR_UNSUPPORTED;
#else
    if (!engine) return UCS_ERR_INVALID_PARAM;
    if (engine->error != UCS_OK) return engine->error;
    tq_ucx *channel = engine->channel;
    tq_ucx_progress *previous = channel->progress;
    channel->progress = engine->observation;
    ucs_status_t status = channel->owner->error;
    if (status == UCS_OK) status = channel->error;
    // Only this owner retires slots. Another owner's progress may publish a
    // completion, but never changes this engine's queues or byte credits.
    for (size_t i = 0; status == UCS_OK && i < engine->max_operations; ++i) {
        rma_slot *entry = &engine->slots[i];
        if (!entry->request || request_status(entry->request) == UCS_INPROGRESS) continue;
        status = request_status(entry->request);
        retire_read(engine, entry, status);
    }
    double instant = now();
    for (tq_ucx_read_batch *b = engine->batches; status == UCS_OK && b; b = b->next)
        if (b->status == UCS_INPROGRESS && instant >= b->deadline) status = UCS_ERR_TIMED_OUT;
    // Let a real Read complete before filling this owner's pipeline. This
    // limits the initial burst without synthetic traffic or a new byte budget.
    size_t operation_limit = engine->stats.completed ? engine->max_operations : 1;
    // One bounded refill turn. Round-robin requests, then round-robin peers;
    // all requests share the same slots and byte ledger.
    for (size_t posted = 0; status == UCS_OK && engine->free_slots &&
                            engine->live && engine->active < operation_limit &&
                            posted < operation_limit; ++posted) {
        tq_ucx_read_batch *batch = NULL;
        rma_lane *lane = NULL;
        size_t index = 0;
        size_t request_ops = engine->max_operations / engine->live + (engine->max_operations % engine->live != 0);
        size_t request_bytes = engine->max_bytes / engine->live + (engine->max_bytes % engine->live != 0);
        for (size_t visited = 0; visited < engine->count; ++visited) {
            tq_ucx_read_batch *b = engine->cursor;
            engine->cursor = b->next ? b->next : engine->batches;
            if (b->status != UCS_INPROGRESS || b->active >= request_ops) continue;
            size_t available = engine->max_bytes - engine->bytes;
            if (b->active) {
                if (b->bytes >= request_bytes) continue;
                if (available > request_bytes - b->bytes) available = request_bytes - b->bytes;
            }
            lane = take_read(&b->schedule, b->reads, request_ops, request_bytes, available, &index);
            if (lane) { batch = b; break; }
        }
        if (!batch) break;
        const tq_ucx_read *read = &batch->reads[index];
        rma_slot *entry = engine->free_slots;
        engine->free_slots = entry->next;
        entry->next = NULL; entry->index = index; entry->lane = lane; entry->batch = batch;
        void *request = post_read(channel, read, batch->traces ? &batch->traces[index] : NULL);
        if (UCS_PTR_IS_ERR(request)) {
            entry->next = engine->free_slots; engine->free_slots = entry;
            status = UCS_PTR_STATUS(request); break;
        }
        ++batch->stats.submitted; ++engine->stats.submitted;
        if (!request) {
            ++batch->stats.completed; batch->stats.completed_bytes += read->length;
            ++engine->stats.completed; engine->stats.completed_bytes += read->length;
            completed_lane(&batch->schedule, lane); batch_complete(batch);
            entry->next = engine->free_slots; engine->free_slots = entry;
        } else {
            entry->request = request;
            ++engine->active; engine->bytes += read->length;
            ++batch->active; batch->bytes += read->length;
            ++lane->active; lane->bytes += read->length;
            if (engine->active > engine->stats.peak_operations) engine->stats.peak_operations = engine->active;
            if (engine->bytes > engine->stats.peak_bytes) engine->stats.peak_bytes = engine->bytes;
            if (batch->active > batch->stats.peak_operations) batch->stats.peak_operations = batch->active;
            if (batch->bytes > batch->stats.peak_bytes) batch->stats.peak_bytes = batch->bytes;
        }
    }
    if (status != UCS_OK) status = abort_reads(engine, status);
    else if (engine->live) { progress(channel); status = UCS_INPROGRESS; }
    channel->progress = previous;
    return status;
#endif
}

int tq_ucx_read_result(tq_ucx_read_batch *batch, tq_ucx_read_stats *stats) {
#if (UCP_API_MAJOR == 1) && (UCP_API_MINOR < 23)
    (void)batch; (void)stats; return UCS_ERR_UNSUPPORTED;
#else
    if (!batch || !stats) return UCS_ERR_INVALID_PARAM;
    *stats = batch->stats; return batch->status;
#endif
}

int tq_ucx_read_engine_stats(tq_ucx_read_engine *engine, tq_ucx_read_stats *stats) {
#if (UCP_API_MAJOR == 1) && (UCP_API_MINOR < 23)
    (void)engine; (void)stats; return UCS_ERR_UNSUPPORTED;
#else
    if (!engine || !stats) return UCS_ERR_INVALID_PARAM;
    *stats = engine->stats; return engine->error;
#endif
}

int tq_ucx_read_release(tq_ucx_read_batch *batch) {
#if (UCP_API_MAJOR == 1) && (UCP_API_MINOR < 23)
    (void)batch; return UCS_ERR_UNSUPPORTED;
#else
    if (!batch) return UCS_ERR_INVALID_PARAM;
    if (batch->status == UCS_INPROGRESS) return UCS_ERR_BUSY;
    tq_ucx_read_engine *engine = batch->engine;
    tq_ucx_read_batch **link = &engine->batches;
    while (*link != batch) link = &(*link)->next;
    *link = batch->next;
    if (engine->cursor == batch) engine->cursor = batch->next ? batch->next : engine->batches;
    --engine->count; engine->planned -= batch->count;
    free_schedule(&batch->schedule); free(batch->ranges); free(batch);
    return UCS_OK;
#endif
}

int tq_ucx_read_cancel(tq_ucx_read_engine *engine) {
#if (UCP_API_MAJOR == 1) && (UCP_API_MINOR < 23)
    (void)engine; return UCS_ERR_UNSUPPORTED;
#else
    if (!engine) return UCS_ERR_INVALID_PARAM;
    if (engine->error != UCS_OK) return engine->error;
    tq_ucx_progress *previous = engine->channel->progress;
    engine->channel->progress = engine->observation;
    int status = engine->live ? abort_reads(engine, UCS_ERR_CANCELED) : UCS_OK;
    engine->channel->progress = previous;
    return status;
#endif
}

void tq_ucx_read_engine_destroy(tq_ucx_read_engine *engine) {
#if (UCP_API_MAJOR == 1) && (UCP_API_MINOR < 23)
    (void)engine;
#else
    if (!engine) return;
    tq_ucx_read_cancel(engine);
    while (engine->batches) tq_ucx_read_release(engine->batches);
    if (engine->observation) {
        tq_ucx_progress *p = engine->observation;
        p->end = now_ns();
        outside_progress(p, p->calls ? p->last_return : p->start, p->end, p->calls ? 2 : 0);
    }
    engine->channel->owner->read_engine = NULL;
    free(engine->slots); free(engine);
#endif
}

// Existing callers retain their synchronous contract through the same pump.
int tq_ucx_readv(tq_ucx *channel, const tq_ucx_read *reads, size_t count,
                size_t max_operations, size_t max_bytes, double timeout,
                tq_ucx_frame *traces, tq_ucx_progress *p, tq_ucx_read_stats *stats) {
    if (!stats) return UCS_ERR_INVALID_PARAM;
    memset(stats, 0, sizeof(*stats));
    if (!channel || !channel->rma) return UCS_ERR_UNSUPPORTED;
#if (UCP_API_MAJOR == 1) && (UCP_API_MINOR < 23)
    (void)reads; (void)count; (void)max_operations; (void)max_bytes;
    (void)timeout; (void)traces; (void)p;
    return UCS_ERR_UNSUPPORTED;
#else
    if (!max_operations || !max_bytes || !isfinite(timeout) || timeout <= 0 ||
        (!reads && count)) return UCS_ERR_INVALID_PARAM;
    if (channel->owner->error != UCS_OK) return channel->owner->error;
    if (channel->error != UCS_OK) return channel->error;
    if (!channel->endpoint) return UCS_ERR_NOT_CONNECTED;
    if (!count) return UCS_OK;
    tq_ucx_read_engine *engine = NULL;
    size_t depth = max_operations < count ? max_operations : count;
    int status = tq_ucx_read_engine_create(channel, 1, depth, max_bytes, count, p, &engine);
    if (status != UCS_OK) return status;
    tq_ucx_read_batch *batch = NULL;
    status = tq_ucx_read_begin(engine, reads, count, timeout, traces, &batch);
    if (status == UCS_OK) {
        while ((status = tq_ucx_read_poll(engine)) == UCS_INPROGRESS) {}
        tq_ucx_read_result(batch, stats);
    }
    tq_ucx_read_engine_destroy(engine);
    return status;
#endif
}
