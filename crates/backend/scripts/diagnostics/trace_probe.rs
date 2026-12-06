// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

// Isolated recorder cost, not transport throughput. Invoke in fresh processes.
#[test]
#[ignore = "explicit recorder diagnostic with private trace output"]
fn recorder_submission_probe() {
    use std::sync::Barrier;
    use std::time::Instant;
    assert!(
        configured().unwrap(),
        "set TQ_TRACE_DIR for this explicit probe"
    );
    let batch = std::env::var("TQ_TRACE_PROBE_BATCH").as_deref() == Ok("1");
    let workers = 8;
    let samples = 8192;
    for round in 1..=2 {
        let barrier = Arc::new(Barrier::new(workers + 1));
        let context = api_context();
        let total = std::thread::scope(|scope| {
            let mut tasks = vec![];
            for owner in 0..workers {
                let barrier = Arc::clone(&barrier);
                tasks.push(scope.spawn(move || {
                    let mut context = context;
                    context.0[4] = owner as u64;
                    let origin = now();
                    barrier.wait();
                    let started = Instant::now();
                    if batch {
                        record_many(
                            "trace.probe",
                            (0..samples).map(|i| Sample {
                                context,
                                start: origin + i,
                                duration: 1,
                                bytes: 0,
                                status: 0,
                                values: [i, 0, 0, 0],
                            }),
                        );
                    } else {
                        let _context = enter(context);
                        for i in 0..samples {
                            record("trace.probe", origin + i, 1, 0, 0, [i, 0, 0, 0]);
                        }
                    }
                    started.elapsed().as_secs_f64() * 1000.
                }));
            }
            let started = Instant::now();
            barrier.wait();
            let producer_ms: Vec<_> = tasks.into_iter().map(|task| task.join().unwrap()).collect();
            let flush_start = Instant::now();
            let file = flush().expect("probe must not lose records");
            let flush_ms = flush_start.elapsed().as_secs_f64() * 1000.;
            (
                started.elapsed().as_secs_f64() * 1000.,
                producer_ms,
                flush_ms,
                file,
            )
        });
        println!(
            "TRACE_PROBE {}",
            serde_json::json!({
                "round": round, "batch":batch,"workers":workers,"events_per_worker":samples,
                "capture_and_flush_ms":total.0,"producer_ms":total.1,"flush_ms":total.2,
                "scope":"synthetic metadata ingestion and JSON flush; no network payload"
            })
        );
        let text = std::fs::read_to_string(total.3).unwrap();
        let events: Vec<serde_json::Value> = text
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        let mut ordinals = vec![vec![]; workers];
        for event in events
            .iter()
            .filter(|event| event["n"] == "trace.probe" && event["c"][2] == context.0[2])
        {
            let owner = event["c"][4].as_u64().unwrap() as usize;
            ordinals[owner].push(event["v"][0].as_u64().unwrap());
        }
        assert!(
            ordinals
                .iter()
                .all(|values| *values == (0..samples).collect::<Vec<_>>())
        );
        let checkpoint = events.last().unwrap();
        assert_eq!(checkpoint["dropped"], 0);
        assert!(checkpoint["error"].is_null());
    }
}
