// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

fn main() {
    println!("cargo:rerun-if-changed=rust/transport/ucx_trace.h");
    println!("cargo:rerun-if-changed=rust/transport/ucx.c");
    println!("cargo:rerun-if-changed=rust/transport/ucx_rma.h");
    println!("cargo:rerun-if-changed=rust/transport/ucx_control.h");
    if std::env::var_os("CARGO_FEATURE_UCX").is_some() {
        let ucx = pkg_config::Config::new()
            .atleast_version("1.12")
            .cargo_metadata(false)
            .probe("ucx")
            .expect("UCX headers/library required: install libucx-dev or set PKG_CONFIG_PATH");
        cc::Build::new()
            .file("rust/transport/ucx.c")
            .includes(ucx.include_paths)
            .flag_if_supported("-std=c11")
            .compile("tq_ucx");
        // Link UCX after the shim so --as-needed keeps its shared libraries.
        let linked = pkg_config::Config::new().probe("ucx").unwrap();
        // Spawned workers may not retain the build shell's LD_LIBRARY_PATH.
        // Keep the selected UCX installation discoverable by the dynamic loader.
        for path in linked.link_paths {
            println!("cargo:rustc-link-arg=-Wl,-rpath,{}", path.display());
        }
    }
}
