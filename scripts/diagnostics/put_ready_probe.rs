// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

// Native scheduling control with real storage RPCs; never a public API result.
// Inputs here are immutable Rust allocations, not borrowed Python objects.
use super::*;
use crate::{
    batch_budget::Budget,
    batch_put::{PutPlan, PutRun, Work},
    protocol::{ColumnLayout, RowLayout},
};
use std::{collections::VecDeque, sync::mpsc};

struct Config {
    rows: usize,
    columns: usize,
    row_bytes: usize,
    chunk_bytes: usize,
    capacity: usize,
    slots: usize,
    workers: usize,
    owners: usize,
    rounds: usize,
}

struct Pending {
    // Drain the RPC before releasing its byte/slot credit, also on failure.
    reply: PendingRequest,
    work: Work,
}

fn consume(pending: &mut VecDeque<Pending>) {
    let pending = pending.pop_front().unwrap();
    let packet = pending.reply.wait(&mut RequestProfile::new(false)).unwrap();
    assert_eq!(packet.len(), 1);
    let response: Response = rmp_serde::from_slice(&packet[0]).unwrap();
    assert!(response.error.is_none(), "{:?}", response.error);
    assert_eq!(response.keys, pending.work.request.keys);
    assert_eq!(response.tags.len(), response.keys.len());
}

fn request(op: &str, keys: Vec<String>, partition: &str) -> Request {
    Request {
        version: protocol::VERSION,
        op: op.into(),
        partition: partition.into(),
        keys,
        fields: vec![],
        select_fields: None,
        tags: None,
        callback: None,
        parser_args: None,
        finalize: true,
        compact_fields: false,
        read_lease: None,
        trace: None,
        ..Default::default()
    }
}

fn call(client: &Client, request: &Request) -> Packet {
    let header = rmp_serde::to_vec_named(request).unwrap();
    let mut profile = RequestProfile::new(false);
    let packet = client
        .call_prepared(
            client.snapshot(&[&header], &mut profile).unwrap(),
            &mut profile,
        )
        .unwrap();
    let response: Response = rmp_serde::from_slice(&packet[0]).unwrap();
    assert!(response.error.is_none(), "{:?}", response.error);
    packet
}

fn verify(client: &Client, source: &[Vec<u8>], config: &Config, partition: &str) -> usize {
    let rows_per_chunk = config.chunk_bytes / (config.columns * config.row_bytes);
    let mut bytes = 0;
    for start in (0..config.rows).step_by(rows_per_chunk) {
        let end = (start + rows_per_chunk).min(config.rows);
        let keys = (start..end).map(|r| format!("test_key_{r}")).collect();
        let packet = call(client, &request("get", keys, partition));
        let response: Response = rmp_serde::from_slice(&packet[0]).unwrap();
        assert_eq!(response.fields.len(), config.columns);
        for (field, payload) in response.fields.iter().zip(packet.iter().skip(1)) {
            let column: usize = field.name.strip_prefix("field_").unwrap().parse().unwrap();
            assert_eq!(
                payload,
                &source[column][start * config.row_bytes..end * config.row_bytes]
            );
            bytes += payload.len();
        }
    }
    call(client, &request("clear", vec![], partition));
    bytes
}

fn run(config: Config, backend: &str, endpoints: Vec<String>) -> serde_json::Value {
    assert!(config.rows > 0 && config.columns > 0 && config.row_bytes >= 16);
    let row_size = config.columns.checked_mul(config.row_bytes).unwrap();
    let total = config.rows.checked_mul(row_size).unwrap();
    assert!(config.chunk_bytes >= row_size && config.capacity >= config.chunk_bytes);
    assert!(total <= 16 * 1024usize.pow(3));
    let rows_per_chunk = config.chunk_bytes / row_size;
    let chunks = config.rows.div_ceil(rows_per_chunk);
    let source: Vec<Vec<u8>> = (0..config.columns)
        .map(|c| {
            let mut data = vec![0; config.rows * config.row_bytes];
            for (r, row) in data.chunks_mut(config.row_bytes).enumerate() {
                row.fill(((r * 17 + c * 31) % 251) as u8);
                row[..8].copy_from_slice(&(r as u64).to_le_bytes());
                row[8..16].copy_from_slice(&(c as u64).to_le_bytes());
            }
            data
        })
        .collect();
    let mut measurements = vec![];
    for mode in ["serial", "window_join", "block_ready"] {
        let setup = Instant::now();
        let client = Arc::new(
            Client::new(
                backend.into(),
                endpoints.clone(),
                config.owners,
                Duration::from_secs(120),
                config.workers,
                config.slots,
                config.capacity / 2,
            )
            .unwrap(),
        );
        client.prepare_connections().unwrap();
        client.copies.run(|| ()).unwrap();
        let setup_seconds = setup.elapsed().as_secs_f64();
        let budget = Budget::new(config.capacity, config.slots, 120.).unwrap();
        let mut rounds = vec![];
        for round in 1..=config.rounds {
            let partition = format!("ready-probe-{mode}-{round}");
            let start = Instant::now();
            let layout = (0..config.columns)
                .map(|c| ColumnLayout {
                    name: format!("field_{c}"),
                    kind: "tensor".into(),
                    dtype: "float32".into(),
                    layout: RowLayout::Dense {
                        shape: vec![config.row_bytes / 4],
                        size: config.row_bytes,
                    },
                })
                .collect();
            let plan = PutPlan::new(
                (0..config.rows).map(|r| format!("test_key_{r}")).collect(),
                partition.clone(),
                layout,
                None,
                None,
                config.chunk_bytes,
            )
            .unwrap();
            let mut run = PutRun::new(
                client.clone(),
                plan,
                budget.clone(),
                RequestProfile::new(false),
            );
            let mut pending = VecDeque::new();
            let (mut produced, mut peak, mut windows) = (0usize, 0usize, 0usize);
            let mut records = vec![];
            while produced < chunks {
                // Reuse already completed credit without waiting to fill a window.
                // The peek retains the result; consume performs original validation.
                while pending
                    .front_mut()
                    .is_some_and(|p: &mut Pending| p.reply.probe_ready())
                {
                    consume(&mut pending);
                }
                let mut window = vec![];
                loop {
                    let weight =
                        (config.rows - produced * rows_per_chunk).min(rows_per_chunk) * row_size;
                    let weight = client.snapshot_capacity(weight, config.capacity).unwrap_or(weight);
                    let (used, slots) = budget.usage().unwrap();
                    if weight > config.capacity - used || slots == config.slots {
                        if !window.is_empty() {
                            break;
                        }
                        consume(&mut pending);
                        continue;
                    }
                    let work = run.advance().unwrap().unwrap();
                    let payload = source
                        .iter()
                        .zip(&work.ranges)
                        .map(|(s, r)| &s[r.clone()])
                        .collect::<Vec<_>>();
                    window.push((produced, work, payload));
                    produced += 1;
                    peak = peak.max(budget.usage().unwrap().0);
                    if produced == chunks || mode == "serial" {
                        break;
                    }
                }
                windows += 1;
                let count = window.len();
                let submit = |(index, work, prepared, ready): (
                    usize,
                    Work,
                    PreparedRequest,
                    f64,
                ),
                              pending: &mut VecDeque<Pending>,
                              records: &mut Vec<serde_json::Value>| {
                    let before = start.elapsed().as_secs_f64();
                    // Mechanism only: blocking admission is allowed with immutable
                    // Rust inputs and no Python callbacks. Not a GIL-safe API path.
                    let reply = client
                        .submit_prepared(prepared, &mut RequestProfile::new(false))
                        .unwrap();
                    let submitted = start.elapsed().as_secs_f64();
                    records.push(serde_json::json!({"chunk":index,"window":windows,"copy_ready_seconds":ready,
                        "submit_start_seconds":before,"submitted_seconds":submitted}));
                    pending.push_back(Pending { reply, work });
                };
                if mode == "serial" {
                    let (index, mut work, payload) = window.pop().unwrap();
                    let prepared = client
                        .snapshot_put(&work.request, &payload, work.snapshot.take(), &mut RequestProfile::new(false))
                        .unwrap();
                    submit(
                        (index, work, prepared, start.elapsed().as_secs_f64()),
                        &mut pending,
                        &mut records,
                    );
                } else {
                    // Same pool, same bounded credit, exact original shard copy.
                    // scope joins every source borrow on error/unwind as well.
                    let (sender, receiver) = mpsc::channel();
                    let mut deferred = vec![];
                    client
                        .copies
                        .scope(|scope| {
                            for (index, mut work, payload) in window {
                                let sender = sender.clone();
                                let client = &client;
                                scope.spawn(move |_| {
                                    let prepared = client.snapshot_put(
                                        &work.request,
                                        &payload,
                                        work.snapshot.take(),
                                        &mut RequestProfile::new(false),
                                    );
                                    assert!(
                                        sender
                                            .send((
                                                index,
                                                work,
                                                prepared,
                                                start.elapsed().as_secs_f64()
                                            ))
                                            .is_ok()
                                    );
                                });
                            }
                            drop(sender);
                            for (index, work, prepared, ready) in receiver {
                                let item = (index, work, prepared.unwrap(), ready);
                                if mode == "block_ready" {
                                    submit(item, &mut pending, &mut records);
                                } else {
                                    deferred.push(item);
                                }
                            }
                        })
                        .unwrap();
                    if mode == "window_join" {
                        deferred.sort_by_key(|item| item.0);
                        for item in deferred {
                            submit(item, &mut pending, &mut records);
                        }
                    }
                }
                assert_eq!(records.len(), produced);
                assert!(count <= config.slots && budget.usage().unwrap().0 <= config.capacity);
            }
            while !pending.is_empty() {
                consume(&mut pending);
            }
            assert_eq!(budget.usage().unwrap(), (0, 0));
            let seconds = start.elapsed().as_secs_f64();
            assert_eq!(verify(&client, &source, &config, &partition), total);
            records.sort_by_key(|r| r["chunk"].as_u64().unwrap());
            assert_eq!(records.len(), chunks);
            rounds.push(serde_json::json!({"round":round,"seconds":seconds,"payload_bytes":total,
                "mechanism_payload_gbps":total as f64 * 8. / seconds / 1e9,"peak_payload_credit":peak,
                "verified_bytes":total,"windows":windows,"chunks":records}));
        }
        client.close();
        measurements
            .push(serde_json::json!({"mode":mode,"setup_seconds":setup_seconds,"rounds":rounds}));
    }
    serde_json::json!({"schema":"tq.put-ready.v1","api_measurement":false,"physical_link_measurement":false,
        "rows":config.rows,"columns":config.columns,"row_bytes":config.row_bytes,"chunk_bytes":config.chunk_bytes,
        "capacity":config.capacity,"slots":config.slots,"workers":config.workers,"owners":config.owners,
        "source_bytes":total,"measurements":measurements,
        "scope":"Native immutable source, real PUT RPCs; includes planning/copy/submit/drain and response checks. Excludes source initialization, connection/pool setup, full readback/clear, Python adapters and shutdown. Blocking admission is NOT safe for a Python borrowed-input implementation."})
}

#[test]
fn ready_control_checks_real_storage_tail_rows_and_credit() {
    let mut servers: Vec<_> = (0..2)
        .map(|_| crate::transport::Server::start("zmq", "tcp://127.0.0.1:*", 2, 0).unwrap())
        .collect();
    let data = run(
        Config {
            rows: 19,
            columns: 3,
            row_bytes: 64,
            chunk_bytes: 1024,
            capacity: 2048,
            slots: 2,
            workers: 2,
            owners: 2,
            rounds: 2,
        },
        "zmq",
        servers.iter().map(|s| s.endpoint.clone()).collect(),
    );
    for case in data["measurements"].as_array().unwrap() {
        for round in case["rounds"].as_array().unwrap() {
            assert_eq!(round["verified_bytes"], 19 * 3 * 64);
            assert_eq!(round["chunks"].as_array().unwrap().len(), 4);
            assert!(round["peak_payload_credit"].as_u64().unwrap() <= 2048);
        }
    }
    for s in &mut servers {
        s.close().unwrap();
    }
}

#[test]
#[ignore = "explicit real-peer scheduling control, not Python API throughput"]
fn original_medium_put_ready() {
    let endpoints =
        serde_json::from_str(&std::env::var("TQ_PUT_READY_ENDPOINTS").unwrap()).unwrap();
    let result = run(
        Config {
            rows: 4096,
            columns: 15,
            row_bytes: 131072,
            chunk_bytes: 64 * 1024 * 1024,
            capacity: 512 * 1024 * 1024,
            slots: 8,
            workers: 32,
            owners: 8,
            rounds: 2,
        },
        "ucx",
        endpoints,
    );
    println!("TQPUTREADY {result}");
}
