// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

// Metadata-only CPU diagnostic; small synthetic payload is not API throughput.

use super::*;
use std::{hint::black_box, time::Instant};
#[test]
#[ignore = "isolated metadata diagnostic; not API or RDMA throughput"]
fn measure_read_leases() {
    for (rows, columns) in [(2048usize, 1usize), (2048, 15), (8192, 15), (2048, 64)] {
        let fields: Vec<_> = (0..columns).map(|index| format!("field_{index}")).collect();
        let mut storage = SimpleStorage::default();
        let ids: Vec<_> = (0..rows as u64).collect();
        let start = Instant::now();
        for chunk in ids.chunks(17) {
            let layout: Vec<_> = fields
                .iter()
                .map(|name| Field {
                    name: name.clone(),
                    kind: "tensor".into(),
                    dtype: "uint8".into(),
                    shapes: vec![vec![2, 4]; chunk.len()].into(),
                    sizes: vec![8usize; chunk.len()].into(),
                })
                .collect();
            storage.put(chunk, &layout, vec![vec![42u8; chunk.len() * 8]; columns]);
        }
        let install_ms = start.elapsed().as_secs_f64() * 1000.;
        for permuted in [false, true] {
            let query: Vec<_> = (0..rows)
                .map(|i| {
                    if permuted {
                        ((i * 513) % rows) as u64
                    } else {
                        i as u64
                    }
                })
                .collect();
            let capture = || -> Vec<ColumnReadLease> {
                fields
                    .iter()
                    .map(|name| {
                        storage
                            .read_lease(&query, name, "tensor", "uint8", usize::MAX)
                            .unwrap()
                    })
                    .collect()
            };
            let checked = capture();
            assert_eq!(checked.len(), columns);
            for column in &checked {
                assert_eq!(column.payload_bytes, rows * 8);
                assert_eq!(column.field.sizes.len(), rows);
                assert!(
                    column
                        .ranges
                        .iter()
                        .all(|part| part.as_ref().iter().all(|b| *b == 42))
                );
            }
            drop(checked);
            for round in 1..=2 {
                let repetitions = 20;
                let t = Instant::now();
                for _ in 0..repetitions {
                    black_box(capture());
                }
                println!(
                    "STORAGE_METADATA {}",
                    serde_json::json!({"rows":rows,"columns":columns,"permuted":permuted,"round":round,"repetitions":repetitions,"mean_capture_ms":t.elapsed().as_secs_f64()*1000./repetitions as f64,"install_ms":install_ms,"payload_bytes_per_cell":8})
                );
            }
        }
    }
}
