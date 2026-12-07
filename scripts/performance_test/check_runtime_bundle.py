# Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2026 The TransferQueue Team
# SPDX-License-Identifier: Apache-2.0

"""Check an unpacked Linux runtime bundle before installation or submission."""

import argparse
import hashlib
import json
import platform
import sys
import zipfile
from pathlib import Path

from packaging.tags import compatible_tags, cpython_tags, sys_tags
from packaging.utils import parse_wheel_filename


def linux_tags(architecture, python_version, glibc):
    """Use the destination's ABI and glibc floor, not the submission host's."""
    major, minor = map(int, glibc.split("."))
    if major != 2 or minor < 17:
        raise ValueError("Cross-target validation requires glibc >= 2.17")
    oldest = 5 if architecture == "x86_64" else 17
    platforms = [f"manylinux_2_{version}_{architecture}" for version in range(minor, oldest - 1, -1)]
    platforms.append(f"manylinux2014_{architecture}")
    if architecture == "x86_64":
        platforms += ["manylinux2010_x86_64", "manylinux1_x86_64"]
    platforms.append(f"linux_{architecture}")
    version = tuple(map(int, python_version.split(".")))
    if len(version) != 2 or version[0] != 3:
        raise ValueError("Specify a CPython 3 major.minor version")
    abi = "cp" + "".join(map(str, version))
    return set(cpython_tags(version, [abi], platforms)) | set(compatible_tags(version, abi, platforms))


def check_elf(header, architecture, name):
    if not header.startswith(b"\x7fELF"):
        return
    machine = int.from_bytes(header[18:20], "little")
    if len(header) < 20 or header[4:6] != b"\x02\x01" or machine != {"x86_64": 62, "aarch64": 183}[architecture]:
        raise ValueError(f"{name}: ELF architecture does not match {architecture}")


def check_bundle(root, manifest, architecture, tags):
    if manifest["architecture"] != architecture:
        raise ValueError(f"Bundle architecture {manifest['architecture']} does not match {architecture}")
    if not any(tag.interpreter == tag.abi == manifest["python_abi"] for tag in tags):
        raise ValueError(f"Bundle Python ABI {manifest['python_abi']} does not match the destination")
    wheels = sorted(root.rglob("*.whl"))
    if not wheels:
        raise ValueError("Runtime bundle contains no wheels")
    if {path.name for path in wheels} != set(manifest["wheels"]):
        raise ValueError("Wheel files differ from the bundle manifest")
    for path in wheels:
        if not parse_wheel_filename(path.name)[3] & tags:
            raise ValueError(f"{path.name}: incompatible Python, architecture or platform tag")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != manifest["wheels"][path.name]:
            raise ValueError(f"{path.name}: checksum mismatch")
        with zipfile.ZipFile(path) as wheel:
            for name in wheel.namelist():
                if not name.endswith("/"):
                    with wheel.open(name) as stream:
                        check_elf(stream.read(20), architecture, f"{path.name}/{name}")
    for path in root.rglob("*"):
        if path.is_file() and path.suffix != ".whl":
            with path.open("rb") as stream:
                check_elf(stream.read(20), architecture, str(path.relative_to(root)))
    return len(wheels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--architecture", choices=("x86_64", "aarch64"))
    parser.add_argument("--python-version", help="Destination CPython major.minor, for example 3.13")
    parser.add_argument("--glibc", help="Destination glibc major.minor, for example 2.28")
    args = parser.parse_args()
    cross_target = (args.architecture, args.python_version, args.glibc)
    if any(cross_target) and not all(cross_target):
        parser.error("Specify --architecture, --python-version and --glibc together")
    architecture = args.architecture or platform.machine()
    if architecture not in ("x86_64", "aarch64"):
        parser.error("Only Linux x86_64 and aarch64 bundles are supported")
    if not any(cross_target) and (sys.platform != "linux" or platform.python_implementation() != "CPython"):
        parser.error("Run on the destination Linux CPython host or specify its target explicitly")
    try:
        tags = linux_tags(*cross_target) if all(cross_target) else set(sys_tags())
        count = check_bundle(args.bundle, json.loads(args.manifest.read_text()), architecture, tags)
    except (ValueError, KeyError, OSError, zipfile.BadZipFile) as error:
        parser.exit(1, f"Runtime bundle rejected: {error}\n")
    print(json.dumps({"architecture": architecture, "compatible_wheels": count}))


if __name__ == "__main__":
    main()
