// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

// Diagnostic LD_PRELOAD library; forwards each verbs call exactly once. Build:
// cc -shared -fPIC -O2 registration_trace.c -ldl -o registration_trace.so
// Set TQ_REGISTRATION_TRACE to an existing private directory before exec.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

struct ibv_pd;
struct ibv_mr;

// An optional profiling preload can sample the same outermost call. Keeping
// hooks outside the timed interval separates sampler setup from verbs work.
extern void tq_registration_profile_begin(void) __attribute__((weak));
extern void tq_registration_profile_end(void) __attribute__((weak));

static _Thread_local int trace_fd = -1;
static _Thread_local pid_t trace_pid;
static _Thread_local size_t trace_bytes;
static _Thread_local unsigned depth;

typedef struct {
    uint64_t time, cpu;
    struct rusage usage;
    unsigned depth;
} observation;

static uint64_t clock_ns(clockid_t clock) {
    struct timespec value = {0};
    clock_gettime(clock, &value);
    return (uint64_t)value.tv_sec * 1000000000 + value.tv_nsec;
}

static observation begin(void) {
    observation value = {0};
    value.depth = depth++;
    if (!value.depth && tq_registration_profile_begin && tq_registration_profile_end)
        tq_registration_profile_begin();
    getrusage(RUSAGE_THREAD, &value.usage);
    value.cpu = clock_ns(CLOCK_THREAD_CPUTIME_ID);
    value.time = clock_ns(CLOCK_MONOTONIC);
    return value;
}

static void record(const char *name, observation start, uintptr_t address,
                   size_t length, uintptr_t handle, unsigned flags, int status, int saved_errno) {
    uint64_t end = clock_ns(CLOCK_MONOTONIC);
    uint64_t cpu = clock_ns(CLOCK_THREAD_CPUTIME_ID) - start.cpu;
    struct rusage usage;
    getrusage(RUSAGE_THREAD, &usage);
    --depth;
    if (!start.depth && tq_registration_profile_begin && tq_registration_profile_end)
        tq_registration_profile_end();
    pid_t pid = getpid();
    if (trace_pid != pid) {
        if (trace_fd >= 0) close(trace_fd);
        trace_pid = pid;
        trace_fd = -1;
        trace_bytes = 0;
        const char *directory = getenv("TQ_REGISTRATION_TRACE");
        if (directory) {
            char path[4096];
            int size = snprintf(path, sizeof(path), "%s/verbs-%d-%ld.jsonl",
                                directory, pid, syscall(SYS_gettid));
            if (size > 0 && (size_t)size < sizeof(path))
                trace_fd = open(path, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
            if (trace_fd < 0) abort();
        }
    }
    // Reserve room for a failure marker. Hitting the diagnostic limit must not
    // abort a caller whose real verbs operation already completed successfully.
    if (trace_fd >= 0) {
        if (trace_bytes >= 4 * 1024 * 1024 - 512) {
            static const char error[] = "{\"type\":\"error\",\"error\":\"registration trace byte limit reached\"}\n";
            if (write(trace_fd, error, sizeof(error) - 1) != sizeof(error) - 1) abort();
            fputs("registration trace byte limit reached; recording stopped\n", stderr);
            close(trace_fd);
            trace_fd = -1;
            errno = saved_errno;
            return;
        }
        char line[512];
        int size = snprintf(line, sizeof(line),
            "{\"n\":\"%s\",\"t\":%"PRIu64",\"d\":%"PRIu64
            ",\"cpu_ns\":%"PRIu64",\"minor_faults\":%ld,\"major_faults\":%ld"
            ",\"depth\":%u,\"address\":%"PRIuPTR",\"bytes\":%zu"
            ",\"handle\":%"PRIuPTR",\"flags\":%u,\"status\":%d,\"errno\":%d}\n",
            name, start.time, end - start.time, cpu,
            usage.ru_minflt - start.usage.ru_minflt,
            usage.ru_majflt - start.usage.ru_majflt, start.depth,
            address, length, handle, flags, status, saved_errno);
        if (size > 0 && (size_t)size < sizeof(line) && write(trace_fd, line, size) == size) {
            trace_bytes += size;
        } else {
            abort();
        }
    }
    errno = saved_errno;
}

// UCX may load the provider locally. Retain that library when the global lookup
// cannot find it, so cached function pointers remain valid for this diagnostic.
static void *resolve(const char *name) {
    void *symbol = dlsym(RTLD_NEXT, name);
    if (!symbol) {
        static _Thread_local void *provider;
        if (!provider) provider = dlopen("libibverbs.so.1", RTLD_NOW | RTLD_NOLOAD);
        if (provider) symbol = dlsym(provider, name);
    }
    if (!symbol) {
        fputs("registration trace could not resolve a verbs symbol\n", stderr);
        abort();
    }
    return symbol;
}

struct ibv_mr *ibv_reg_mr(struct ibv_pd *pd, void *address, size_t length, int flags) {
    typedef struct ibv_mr *(*function)(struct ibv_pd *, void *, size_t, int);
    static _Thread_local function next;
    int incoming_errno = errno;
    if (!next) next = (function)resolve("ibv_reg_mr");
    observation start = begin();
    errno = incoming_errno;
    struct ibv_mr *result = next(pd, address, length, flags);
    record("ibv_reg_mr", start, (uintptr_t)address, length, (uintptr_t)result, flags,
           result ? 0 : -1, errno);
    return result;
}

struct ibv_mr *ibv_reg_mr_iova2(struct ibv_pd *pd, void *address, size_t length,
                                uint64_t iova, unsigned flags) {
    typedef struct ibv_mr *(*function)(struct ibv_pd *, void *, size_t, uint64_t, unsigned);
    static _Thread_local function next;
    int incoming_errno = errno;
    if (!next) next = (function)resolve("ibv_reg_mr_iova2");
    observation start = begin();
    errno = incoming_errno;
    struct ibv_mr *result = next(pd, address, length, iova, flags);
    record("ibv_reg_mr_iova2", start, (uintptr_t)address, length, (uintptr_t)result, flags,
           result ? 0 : -1, errno);
    return result;
}

int ibv_dereg_mr(struct ibv_mr *mr) {
    typedef int (*function)(struct ibv_mr *);
    static _Thread_local function next;
    int incoming_errno = errno;
    if (!next) next = (function)resolve("ibv_dereg_mr");
    uintptr_t handle = (uintptr_t)mr;
    observation start = begin();
    errno = incoming_errno;
    int result = next(mr);
    record("ibv_dereg_mr", start, 0, 0, handle, 0, result, errno);
    return result;
}
