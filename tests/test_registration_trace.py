# Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2026 The TransferQueue Team
# SPDX-License-Identifier: Apache-2.0

"""The optional verbs recorder must preserve calls after its output fills."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.skipif(sys.platform != "linux" or not shutil.which("cc"), reason="Linux C preload test")
@pytest.mark.parametrize("sampling", [False, True])
def test_registration_trace_limit_preserves_forwarding_and_errno(tmp_path, sampling):
    source = Path(__file__).resolve().parents[1] / "scripts/diagnostics/registration_trace.c"
    provider = tmp_path / "provider.c"
    provider.write_text(
        """
#include <errno.h>
#include <stddef.h>
static unsigned calls;
void *ibv_reg_mr(void *pd, void *address, size_t length, int flags) {
    (void)pd; (void)length;
    ++calls;
    errno = flags ? EACCES : EAGAIN;
    return flags ? NULL : address;
}
unsigned mock_registrations(void) { return calls; }
"""
    )
    if sampling:
        with provider.open("a") as stream:
            stream.write(
                """
static unsigned starts, stops;
void tq_registration_profile_begin(void) { ++starts; errno = EIO; }
void tq_registration_profile_end(void) { ++stops; errno = ENOMEM; }
unsigned mock_profile_starts(void) { return starts; }
unsigned mock_profile_stops(void) { return stops; }
"""
            )
    tracer = tmp_path / "trace.so"
    mock = tmp_path / "provider.so"
    for source_file, output in [(source, tracer), (provider, mock)]:
        subprocess.run(
            [
                "cc",
                "-std=c11",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-shared",
                "-fPIC",
                str(source_file),
                "-ldl",
                "-o",
                str(output),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
    code = """
import ctypes, errno
library = ctypes.CDLL(None, use_errno=True)
register = library.ibv_reg_mr
register.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
register.restype = ctypes.c_void_p
buffer = ctypes.create_string_buffer(1)
address = ctypes.addressof(buffer)
for index in range(40000):
    failed = index % 2
    result = register(None, address, 1, failed)
    assert result == (None if failed else address)
    assert ctypes.get_errno() == (errno.EACCES if failed else errno.EAGAIN)
assert library.mock_registrations() == 40000
"""
    if sampling:
        code += """
assert library.mock_profile_starts() == 40000
assert library.mock_profile_stops() == 40000
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        env=dict(os.environ, LD_PRELOAD=f"{tracer}:{mock}", TQ_REGISTRATION_TRACE=str(tmp_path)),
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.stderr.count("registration trace byte limit reached; recording stopped") == 1
    files = list(tmp_path.glob("verbs-*.jsonl"))
    assert len(files) == 1
    assert files[0].stat().st_size <= 4 * 1024 * 1024
    records = [json.loads(line) for line in files[0].read_text().splitlines()]
    assert records[-1] == {"type": "error", "error": "registration trace byte limit reached"}
    assert 0 < len(records) - 1 < 40000
    assert all(record["n"] == "ibv_reg_mr" for record in records[:-1])
