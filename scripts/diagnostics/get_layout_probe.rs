// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

// Layout/output planning only: no payload touch, transport or API throughput.
#[test]
#[ignore = "explicit ordinary Medium metadata-planning diagnostic"]
fn merge_layout_metadata() {
    use crate::row_values::RowValues;
    use std::time::Instant;

    for units in [8, 16] {
        let rows = 4096 / units;
        let positions: Vec<Vec<_>> = (0..units)
            .map(|unit| (unit..4096).step_by(units).collect())
            .collect();
        let batches: Vec<_> = positions
            .iter()
            .map(|positions| ReadBatch {
                pid: std::process::id(),
                request: serde_json::from_value(serde_json::json!({
                    "version":protocol::VERSION,"op":"get","partition":"p","keys":[]
                }))
                .unwrap(),
                keys: positions.iter().map(usize::to_string).collect(),
                fields: (0..15)
                    .map(|column| Field {
                        name: format!("field_{column}"),
                        kind: "tensor".into(),
                        dtype: "float32".into(),
                        shapes: RowValues::Repeated {
                            value: vec![32768],
                            count: rows,
                        },
                        sizes: RowValues::Repeated {
                            value: 32768 * 4,
                            count: rows,
                        },
                    })
                    .collect(),
                order: (0..rows).collect(),
                weights: vec![64 * 1024 * 1024],
                limit: 64 * 1024 * 1024,
                ranges: vec![(0, rows)],
                destination: Destination::Direct(Mutex::new(DirectState::Pending)),
                lease: None,
                sources: vec![],
            })
            .collect();
        let references: Vec<_> = batches.iter().collect();
        for round in 1..=4 {
            let start = Instant::now();
            for _ in 0..100 {
                let (output, schema) = ReadBatch::merged_output(&references, &positions).unwrap();
                assert!(!schema.is_empty());
                std::hint::black_box(&output);
                drop(output);
            }
            println!(
                "{}",
                serde_json::json!({
                    "storage_units":units,"rows":4096,"fields":15,"round":round,"calls":100,
                    "seconds_per_call":start.elapsed().as_secs_f64()/100.0,
                    "scope":"merged layout/output planning and release; no payload touch, network or public API"
                })
            );
        }
    }
}
