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

#ifndef UFFD_USER_MODE_ONLY
#define UFFD_USER_MODE_ONLY 1
#endif

int tq_page_copy_open(void) {
    int flags = O_CLOEXEC | O_NONBLOCK;
    int fd = syscall(SYS_userfaultfd, flags | UFFD_USER_MODE_ONLY);
    // Older kernels lack USER_MODE_ONLY; their ordinary permission check still applies.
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

// The caller owns this fd exclusively and retains disjoint source/output slices.
// Positive: bytes filled as new pages; -1: safe fallback; -2: close fd first.
ssize_t tq_page_copy(int fd, const void *source, void *target, size_t length, size_t page) {
    size_t offset = (-(uintptr_t)target) & (page - 1);
    if (offset >= length) return -1;
    size_t full = (length - offset) & ~(page - 1);
    if (full < 64 * 1024) return -1;
    struct uffdio_register registration = {
        .range = { .start = (uintptr_t)target + offset, .len = full },
        .mode = UFFDIO_REGISTER_MODE_MISSING
    };
    // Only complete pages within the exclusive slice are registered; adjacent
    // grants and allocator metadata never acquire a missing-page handler.
    // Registration can fail after changing part of the range. Closing this
    // owner removes any partial registration before the caller falls back.
    if (ioctl(fd, UFFDIO_REGISTER, &registration) != 0) return -2;
    struct uffdio_copy copy = {
        .dst = registration.range.start,
        .src = (uintptr_t)source + offset,
        .len = full,
        .mode = UFFDIO_COPY_MODE_DONTWAKE
    };
    int complete = ioctl(fd, UFFDIO_COPY, &copy) == 0 && copy.copy == (int64_t)full;
    if (ioctl(fd, UFFDIO_UNREGISTER, &registration.range) != 0) return -2;
    if (!complete) return -1;
    memcpy(target, source, offset);
    size_t tail = offset + full;
    memcpy((char *)target + tail, (const char *)source + tail, length - tail);
    return (ssize_t)full;
}
