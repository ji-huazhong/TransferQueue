// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

mod catalog;
mod batch_budget;
mod batch_put;
mod batch_read;
mod buffers;
mod client;
mod storage_index;
mod copy_executor;
mod copy_observation;
mod object_column;
mod output;
mod output_allocation;
mod protocol;
mod python;
mod read_plan;
mod read_snapshot;
mod routing;
mod row_values;
mod server;
mod simple_storage;
mod trace;
mod transport;

type Result<T> = std::result::Result<T, String>;
