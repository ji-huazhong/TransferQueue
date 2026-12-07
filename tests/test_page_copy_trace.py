# Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2026 The TransferQueue Team
# SPDX-License-Identifier: Apache-2.0

"""Optional fill sampling must not change values, errors or early returns."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.skipif(sys.platform != "linux" or not shutil.which("cc"), reason="Linux page-fill hook test")
@pytest.mark.parametrize("hooks", [[], ["HOOK_BEGIN"], ["HOOK_BEGIN", "HOOK_END"]])
def test_page_fill_profiling_preserves_results_and_errno(tmp_path, hooks):
    source = Path(__file__).resolve().parents[1] / "rust/page_copy.c"
    probe = tmp_path / "probe.c"
    probe.write_text(
        r"""
#define ioctl probe_ioctl
#include "PAGE_COPY"
#include <assert.h>
#include <stdarg.h>
#include <stdlib.h>

static unsigned starts, ends, calls;
static int failure, partial;
#ifdef HOOK_BEGIN
void tq_registration_profile_begin(void) { ++starts; errno = EBADF; }
#endif
#ifdef HOOK_END
void tq_registration_profile_end(void) { ++ends; errno = ENOSPC; }
#endif

int probe_ioctl(int fd, unsigned long request, ...) {
    assert(fd == 17);
    if (failure) { errno = EACCES; return -1; }
    va_list args;
    va_start(args, request);
    void *argument = va_arg(args, void *);
    va_end(args);
    if (request == UFFDIO_COPY) {
        struct uffdio_copy *copy = argument;
        memcpy((void *)copy->dst, (const void *)copy->src, copy->len);
        copy->copy = (int64_t)copy->len - partial;
    } else {
        assert(request == UFFDIO_ZEROPAGE);
        struct uffdio_zeropage *zero = argument;
        memset((void *)zero->range.start, 0, zero->range.len);
    }
    return 0;
}

static void verify(size_t offset, size_t length, int error, int short_copy) {
    const size_t page = 4096, capacity = 8 * page;
    unsigned char *target = aligned_alloc(page, capacity);
    unsigned char *source = malloc(capacity);
    assert(target && source && offset + length <= capacity);
    memset(target, 0, capacity);
    for (size_t i = 0; i < capacity; ++i) source[i] = (unsigned char)(i % 251);
    failure = error;
    partial = short_copy;
    errno = EAGAIN;
    ssize_t result = tq_page_fill_copy(17, source, target + offset, length, page,
                                      (uintptr_t)target, (uintptr_t)target + capacity);
    if (error) {
        assert(result == -EACCES && errno == EACCES);
    } else if (short_copy) {
        assert(result == -EIO && errno == EAGAIN);
    } else {
        size_t prefix = (-offset) & (page - 1);
        if (prefix > length) prefix = length;
        assert(result == (ssize_t)((length - prefix) & ~(page - 1)));
        assert(errno == EAGAIN && memcmp(source, target + offset, length) == 0);
    }
    ++calls;
#if defined(HOOK_BEGIN) && defined(HOOK_END)
    assert(starts == calls && ends == calls);
#else
    assert(starts == 0 && ends == 0);
#endif
    free(source);
    free(target);
}

int main(void) {
    verify(0, 0, 0, 0);
    verify(0, 16384, 0, 0);
    verify(7, 20480 + 23, 0, 0);
    verify(0, 4096, 1, 0);
    verify(7, 4096, 1, 0);
    verify(0, 4096, 0, 1);
    return 0;
}
""".replace("PAGE_COPY", str(source))
    )
    executable = tmp_path / "probe"
    subprocess.run(
        [
            "cc",
            "-std=c11",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            *[f"-D{hook}" for hook in hooks],
            str(probe),
            "-o",
            str(executable),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    subprocess.run([str(executable)], check=True, capture_output=True, text=True, timeout=60)
