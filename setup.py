# SPDX-License-Identifier: Apache-2.0
import os

from setuptools import setup
from setuptools_rust import Binding, RustExtension

build_ucx = os.environ.get("TQ_BUILD_UCX") == "1"

setup(
    rust_extensions=[
        RustExtension(
            "transfer_queue._rust",
            path="crates/backend/Cargo.toml",
            binding=Binding.PyO3,
            features=["ucx"] if build_ucx else [],
            args=["--locked"],
            optional=not build_ucx,
        )
    ]
)
