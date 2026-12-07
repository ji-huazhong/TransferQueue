# Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2026 The TransferQueue Team
# SPDX-License-Identifier: Apache-2.0

"""Reject incompatible deployment artifacts before a benchmark is scheduled."""

import hashlib
import importlib.util
import zipfile
from pathlib import Path

import pytest

source = Path(__file__).resolve().parents[1] / "scripts/performance_test/check_runtime_bundle.py"
spec = importlib.util.spec_from_file_location("check_runtime_bundle", source)
bundle = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bundle)


def wheel(tmp_path, tag, machine=183):
    path = tmp_path / f"example-1.0-{tag}.whl"
    header = b"\x7fELF\x02\x01" + bytes(12) + machine.to_bytes(2, "little")
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("example/_native.so", header)
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest()}


@pytest.mark.parametrize("architecture,machine", [("x86_64", 62), ("aarch64", 183)])
def test_matching_native_bundle_and_stable_abi_dependency(tmp_path, architecture, machine):
    hashes = wheel(tmp_path, f"cp311-abi3-manylinux_2_28_{architecture}", machine)
    manifest = dict(architecture=architecture, python_abi="cp313", wheels=hashes)
    assert bundle.check_bundle(tmp_path, manifest, architecture, bundle.linux_tags(architecture, "3.13", "2.32")) == 1


@pytest.mark.parametrize(
    "tag",
    ["cp313-cp313-manylinux_2_28_x86_64", "cp312-cp312-manylinux_2_28_aarch64", "cp313-cp313-manylinux_2_34_aarch64"],
)
def test_wrong_architecture_python_or_glibc_is_rejected(tmp_path, tag):
    manifest = dict(architecture="aarch64", python_abi="cp313", wheels=wheel(tmp_path, tag))
    with pytest.raises(ValueError, match="incompatible"):
        bundle.check_bundle(tmp_path, manifest, "aarch64", bundle.linux_tags("aarch64", "3.13", "2.32"))


def test_mislabeled_native_library_and_changed_artifact_are_rejected(tmp_path):
    hashes = wheel(tmp_path, "cp313-cp313-manylinux_2_28_aarch64", machine=62)
    manifest = dict(architecture="aarch64", python_abi="cp313", wheels=hashes)
    tags = bundle.linux_tags("aarch64", "3.13", "2.32")
    with pytest.raises(ValueError, match="ELF architecture"):
        bundle.check_bundle(tmp_path, manifest, "aarch64", tags)
    manifest["wheels"] = {name: "0" * 64 for name in hashes}
    with pytest.raises(ValueError, match="checksum"):
        bundle.check_bundle(tmp_path, manifest, "aarch64", tags)


def test_manifest_cannot_override_actual_destination(tmp_path):
    manifest = dict(architecture="x86_64", python_abi="cp312", wheels={})
    tags = bundle.linux_tags("aarch64", "3.13", "2.32")
    with pytest.raises(ValueError, match="architecture"):
        bundle.check_bundle(tmp_path, manifest, "aarch64", tags)
    manifest["architecture"] = "aarch64"
    with pytest.raises(ValueError, match="Python ABI"):
        bundle.check_bundle(tmp_path, manifest, "aarch64", tags)
