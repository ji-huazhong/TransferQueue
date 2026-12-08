// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <linux/userfaultfd.h>
#include <stdint.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <unistd.h>
#if defined(__x86_64__)
#include <emmintrin.h>
#endif

#ifndef UFFD_USER_MODE_ONLY
#define UFFD_USER_MODE_ONLY 1
#endif

int tq_page_fill_open(void) {
    int flags = O_CLOEXEC | O_NONBLOCK;
    int fd = syscall(SYS_userfaultfd, flags | UFFD_USER_MODE_ONLY);
    if (fd < 0 && errno == EINVAL) fd = syscall(SYS_userfaultfd, flags);
    if (fd < 0) return -errno;
    struct uffdio_api api = { .api = UFFD_API };
    if (ioctl(fd, UFFDIO_API, &api) != 0) {
        int error = errno;
        close(fd);
        return -error;
    }
    return fd;
}

int tq_page_fill_register(int fd, uintptr_t start, size_t length) {
    struct uffdio_register registration = {
        .range = { .start = start, .len = length },
        .mode = UFFDIO_REGISTER_MODE_MISSING
    };
    if (ioctl(fd, UFFDIO_REGISTER, &registration) != 0) return -errno;
    uint64_t required = (1ULL << _UFFDIO_COPY) | (1ULL << _UFFDIO_ZEROPAGE);
    return (registration.ioctls & required) == required ? 0 : -ENOTSUP;
}

static int prepare_edge(int fd, uintptr_t address, size_t page,
                        uintptr_t start, uintptr_t end) {
    uintptr_t base = address & ~(page - 1);
    if (base < start || base >= end) return 0;
    struct uffdio_zeropage zero = {
        .range = { .start = base, .len = page },
        .mode = UFFDIO_ZEROPAGE_MODE_DONTWAKE
    };
    // Neighbouring fragments may already have initialized this page.
    if (ioctl(fd, UFFDIO_ZEROPAGE, &zero) != 0 && errno != EEXIST) return -errno;
    return 0;
}

static ssize_t fill(int fd, const void *source, void *target, size_t length,
                    size_t page, uintptr_t start, uintptr_t end) {
    if (!length) return 0;
    size_t prefix = (-(uintptr_t)target) & (page - 1);
    if (prefix > length) prefix = length;
    if (prefix) {
        int status = prepare_edge(fd, (uintptr_t)target, page, start, end);
        if (status) return status;
        memcpy(target, source, prefix);
    }
    size_t full = (length - prefix) & ~(page - 1);
    if (full) {
        struct uffdio_copy copy = {
            .dst = (uintptr_t)target + prefix,
            .src = (uintptr_t)source + prefix,
            .len = full,
            .mode = UFFDIO_COPY_MODE_DONTWAKE
        };
        if (ioctl(fd, UFFDIO_COPY, &copy) != 0) return -errno;
        if (copy.copy != (int64_t)full) return -EIO;
    }
    size_t offset = prefix + full;
    if (offset != length) {
        int status = prepare_edge(fd, (uintptr_t)target + offset, page, start, end);
        if (status) return status;
        memcpy((char *)target + offset, (const char *)source + offset, length - offset);
    }
    return (ssize_t)full;
}

// Optional diagnostic hooks cover fills that bypass process_vm_writev. Both
// hooks must exist; profiling must preserve every return value and errno.
extern void tq_registration_profile_begin(void) __attribute__((weak));
extern void tq_registration_profile_end(void) __attribute__((weak));

static int copy_streaming(const void *source, void *target, size_t length) {
#if defined(__x86_64__)
    // SSE2 is part of the x86-64 ABI. Complete cache lines avoid mixing cached
    // and streaming writes; short fragments keep the ordinary copy.
    if (length >= 64 * 1024) {
        const char *input = source;
        char *output = target;
        size_t prefix = (-(uintptr_t)target) & 63;
        memcpy(output, input, prefix);
        size_t offset = prefix;
        for (; length - offset >= 64; offset += 64) {
            __m128i a = _mm_loadu_si128((const __m128i *)(input + offset));
            __m128i b = _mm_loadu_si128((const __m128i *)(input + offset + 16));
            __m128i c = _mm_loadu_si128((const __m128i *)(input + offset + 32));
            __m128i d = _mm_loadu_si128((const __m128i *)(input + offset + 48));
            _mm_stream_si128((__m128i *)(output + offset), a);
            _mm_stream_si128((__m128i *)(output + offset + 16), b);
            _mm_stream_si128((__m128i *)(output + offset + 32), c);
            _mm_stream_si128((__m128i *)(output + offset + 48), d);
        }
        // Drain streaming stores before a worker publishes completion.
        _mm_sfence();
        memcpy(output + offset, input + offset, length - offset);
        return 1;
    }
#endif
    memcpy(target, source, length);
    return 0;
}

int tq_copy_cold_interior(const void *source, void *target, size_t length) {
    if (!length) return 0;
    int profiling = tq_registration_profile_begin && tq_registration_profile_end;
    int saved_errno = errno;
    if (profiling) tq_registration_profile_begin();
    errno = saved_errno;
    int streaming = copy_streaming(source, target, length);
    saved_errno = errno;
    if (profiling) tq_registration_profile_end();
    errno = saved_errno;
    return streaming;
}

ssize_t tq_page_fill_copy(int fd, const void *source, void *target, size_t length,
                          size_t page, uintptr_t start, uintptr_t end) {
    int profiling = tq_registration_profile_begin && tq_registration_profile_end;
    int saved_errno = errno;
    if (profiling) tq_registration_profile_begin();
    errno = saved_errno;
    ssize_t result = fill(fd, source, target, length, page, start, end);
    saved_errno = errno;
    if (profiling) tq_registration_profile_end();
    errno = saved_errno;
    return result;
}
