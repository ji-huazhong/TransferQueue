// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

//! Isolated registered stream + CPU scatter diagnostic. Never a KV transport.
use super::super::{probe_gate::StartGate, stream_layout::Config};
use super::registered::{RegisteredRegion, acknowledgement, control, pattern, transfer_buffers};
use super::registered_group::{Parameters, accept_owner, connect_owner};
use super::*;
use std::{
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{Mutex, mpsc},
    time::Instant,
};

#[path = "ucx_stream_replay.rs"]
mod replay;

enum CopyCommand {
    Window {
        bytes: Arc<Vec<u8>>,
        length: usize,
        offset: usize,
        slot: usize,
        context: trace::Context,
    },
    Verify,
    Close,
}
enum CopyReply {
    Ready(f64),
    Copied(usize),
    Verified(f64),
    Closed(f64),
}

fn copy_worker(
    config: &Config,
    owner: usize,
    executor: Option<&crate::copy_executor::CopyExecutor>,
    commands: mpsc::Receiver<CopyCommand>,
    replies: mpsc::Sender<Result<CopyReply>>,
) -> Result<()> {
    let allocating = Instant::now();
    let mut output = vec![0; config.owner_bytes(owner)];
    let inverse = config.inverse();
    let seed = (owner + 1) as u8;
    replies
        .send(Ok(CopyReply::Ready(allocating.elapsed().as_secs_f64())))
        .map_err(|e| e.to_string())?;
    while let Ok(command) = commands.recv() {
        match command {
            CopyCommand::Window {
                bytes,
                length,
                offset,
                slot,
                context,
            } => {
                let _context = trace::enter(context);
                let span = trace::Span::new("stream.output_copy", length as u64);
                if let Some(executor) = executor {
                    config.scatter_with_executor(
                        &bytes[..length],
                        offset,
                        &mut output,
                        &inverse,
                        executor,
                    )?;
                } else {
                    config.scatter(&bytes[..length], offset, &mut output, &inverse)?;
                }
                span.finish(0);
                // The acknowledgement follows lease release, not just memcpy.
                drop(bytes);
                replies
                    .send(Ok(CopyReply::Copied(slot)))
                    .map_err(|e| e.to_string())?;
            }
            CopyCommand::Verify => {
                let started = Instant::now();
                for (index, &byte) in output.iter().enumerate() {
                    let column_bytes = config.rows * config.row_bytes;
                    let column = index / column_bytes;
                    let row = index % column_bytes / config.row_bytes;
                    let source = column * column_bytes
                        + config.order[row] * config.row_bytes
                        + index % config.row_bytes;
                    if byte != pattern(source) ^ seed {
                        return Err("stream output value mismatch".into());
                    }
                }
                replies
                    .send(Ok(CopyReply::Verified(started.elapsed().as_secs_f64())))
                    .map_err(|e| e.to_string())?;
            }
            CopyCommand::Close => {
                let started = Instant::now();
                drop(output);
                replies
                    .send(Ok(CopyReply::Closed(started.elapsed().as_secs_f64())))
                    .map_err(|e| e.to_string())?;
                return Ok(());
            }
        }
    }
    Ok(())
}

fn copy_reply(replies: &mpsc::Receiver<Result<CopyReply>>, timeout: Duration) -> Result<CopyReply> {
    replies.recv_timeout(timeout).map_err(|e| e.to_string())?
}

struct Group<'a> {
    config: &'a Config,
    copies: Option<&'a crate::copy_executor::CopyExecutor>,
    ready: &'a [StartGate],
    finished: &'a [StartGate],
    epoch: Instant,
    timeout: Duration,
}

fn execute(
    connection: Connection,
    receiving: bool,
    owner: usize,
    group: &Group<'_>,
) -> Result<serde_json::Value> {
    if group.config.packets.is_some() {
        return replay::execute(connection, receiving, owner, group);
    }
    let config = group.config;
    let channel = &connection.channel;
    let timeout = group.timeout;
    let expected = serde_json::to_vec(config).map_err(|e| e.to_string())?;
    let mut bytes = if receiving {
        vec![0; expected.len()]
    } else {
        expected.clone()
    };
    control(channel, &mut bytes, receiving, timeout)?;
    if bytes != expected {
        return Err("stream configuration mismatch".into());
    }
    acknowledgement(channel, !receiving, timeout)?;

    let preparing = Instant::now();
    let source = if receiving {
        None
    } else {
        let mut bytes = vec![0; config.owner_bytes(owner)];
        for (index, byte) in bytes.iter_mut().enumerate() {
            *byte = pattern(index) ^ (owner + 1) as u8;
        }
        Some(Arc::new(bytes))
    };
    let source_prepare_seconds = preparing.elapsed().as_secs_f64();
    let mapping = Instant::now();
    let mut sources = Vec::new();
    if let Some(source) = &source {
        // Full independent source working set, disjoint registrations <= the
        // existing per-region limit. Messages never cross these boundaries.
        let column_bytes = config.rows * config.row_bytes;
        let region_bytes = protocol::MAX_BYTES / config.window_bytes() * config.window_bytes();
        for column in 0..config.columns_for(owner).len() {
            let base = column * column_bytes;
            for start in (0..column_bytes).step_by(region_bytes) {
                let range = base + start..base + (start + region_bytes).min(column_bytes);
                sources.push((
                    range.clone(),
                    RegisteredRegion::new(channel, Arc::clone(source), range)?,
                ));
            }
        }
    }
    let mut windows = Vec::new();
    if receiving {
        for _ in 0..config.slots {
            let bytes = Arc::new(vec![0; config.window_bytes()]);
            windows.push(RegisteredRegion::new(
                channel,
                bytes,
                0..config.window_bytes(),
            )?);
        }
    }
    let setup_map_seconds = mapping.elapsed().as_secs_f64();
    let registration_count = sources.len() + windows.len();
    let registered_bytes = if receiving {
        config.window_bytes() * config.slots
    } else {
        config.owner_bytes(owner)
    };
    let ranges = config.ranges(owner);
    let mut rounds = Vec::new();
    let mut output_allocation_seconds = 0.0;
    let mut output_release_seconds = 0.0;
    thread::scope(|scope| -> Result<()> {
        let (commands, incoming) = mpsc::sync_channel(config.slots);
        let (completed, replies) = mpsc::channel();
        let copier = if receiving && config.copy_output {
            Some(
                thread::Builder::new()
                    .name(format!("stream-copy-{owner}"))
                    .spawn_scoped(scope, move || {
                        let result = catch_unwind(AssertUnwindSafe(|| {
                            copy_worker(config, owner, group.copies, incoming, completed.clone())
                        }))
                        .unwrap_or_else(|_| Err("stream copy worker panicked".into()));
                        if let Err(error) = &result {
                            let _ = completed.send(Err(error.clone()));
                        }
                        result
                    })
                    .map_err(|e| e.to_string())?,
            )
        } else {
            None
        };
        let result = (|| -> Result<()> {
            if copier.is_some() {
                let CopyReply::Ready(seconds) = copy_reply(&replies, timeout)? else {
                    return Err("copy readiness mismatch".into());
                };
                output_allocation_seconds = seconds;
            }
            for round in 0..config.rounds {
                let mut context = trace::namespaced_context();
                context.0[2] = (round + 1) as u64;
                context.0[5] = owner as u64;
                let _context = trace::enter(context);
                group.ready[round].wait(timeout)?;
                acknowledgement(channel, !receiving, timeout)?;
                let started = Instant::now();
                let span = trace::Span::new("stream.round", config.owner_bytes(owner) as u64);
                let mut outstanding = std::collections::VecDeque::new();
                for (index, range) in ranges.iter().enumerate() {
                    group.ready[round].check()?;
                    if receiving {
                        let slot = index % config.slots;
                        if outstanding.len() == config.slots {
                            let waiting = trace::Span::new("stream.copy_wait", 0);
                            let CopyReply::Copied(done) = copy_reply(&replies, timeout)? else {
                                return Err("copy completion mismatch".into());
                            };
                            if outstanding.pop_front() != Some(done) || done != slot {
                                return Err("window lease completion mismatch".into());
                            }
                            waiting.finish(0);
                        }
                        windows[slot].bytes_mut()?; // Refuses mutation while any CPU lease is live.
                        let buffer = windows[slot].send_buffer(0..range.len())?;
                        // SAFETY: exclusively owned window prefix; sync native
                        // call checks exact lengths and drains errors/cancel.
                        unsafe {
                            transfer_buffers(channel, &[buffer], true, timeout)?;
                        }
                        if copier.is_some() {
                            commands
                                .send(CopyCommand::Window {
                                    bytes: windows[slot].shared_bytes(),
                                    length: range.len(),
                                    offset: range.start,
                                    slot,
                                    context,
                                })
                                .map_err(|e| e.to_string())?;
                            outstanding.push_back(slot);
                        }
                    } else {
                        let (_, region) = sources
                            .iter()
                            .find(|(span, _)| span.start <= range.start && range.end <= span.end)
                            .ok_or("stream source lacks registration")?;
                        let buffer = region.send_buffer(range.clone())?;
                        // SAFETY: immutable source Arc and its MR outlive drain.
                        unsafe {
                            transfer_buffers(channel, &[buffer], false, timeout)?;
                        }
                    }
                }
                while let Some(slot) = outstanding.pop_front() {
                    let waiting = trace::Span::new("stream.copy_wait", 0);
                    let CopyReply::Copied(done) = copy_reply(&replies, timeout)? else {
                        return Err("copy drain mismatch".into());
                    };
                    if slot != done {
                        return Err("copy drain order mismatch".into());
                    }
                    waiting.finish(0);
                }
                acknowledgement(channel, !receiving, timeout)?; // Includes receiver copy drain.
                let ended = Instant::now();
                span.finish(0);
                group.finished[round].wait(timeout)?;
                let verifying = Instant::now();
                let mut verification_seconds = 0.0;
                if copier.is_some() {
                    commands
                        .send(CopyCommand::Verify)
                        .map_err(|e| e.to_string())?;
                    let CopyReply::Verified(seconds) = copy_reply(&replies, timeout)? else {
                        return Err("copy verification mismatch".into());
                    };
                    verification_seconds = seconds;
                } else if receiving {
                    // Transport-only control verifies the surviving windows;
                    // it does not claim every overwritten byte was scanned.
                    for (slot, window) in windows.iter().enumerate().take(ranges.len()) {
                        let index = ranges.len() - 1 - (ranges.len() - 1 - slot) % config.slots;
                        let range = &ranges[index];
                        let bytes = window.shared_bytes();
                        if bytes[..range.len()]
                            .iter()
                            .enumerate()
                            .any(|(i, &b)| b != pattern(range.start + i) ^ (owner + 1) as u8)
                        {
                            return Err("stream final window value mismatch".into());
                        }
                    }
                    verification_seconds = verifying.elapsed().as_secs_f64();
                }
                acknowledgement(channel, !receiving, timeout)?;
                rounds.push(serde_json::json!({"round":round+1, "start_ns":started.duration_since(group.epoch).as_nanos() as u64,
                    "end_ns":ended.duration_since(group.epoch).as_nanos() as u64, "seconds":ended.duration_since(started).as_secs_f64(),
                    "payload_bytes":config.owner_bytes(owner), "payload_messages":ranges.len(), "verification_seconds":verification_seconds,
                    "values_verified":true, "full_output_verified":receiving && config.copy_output}));
            }
            if copier.is_some() {
                commands
                    .send(CopyCommand::Close)
                    .map_err(|e| e.to_string())?;
                let CopyReply::Closed(seconds) = copy_reply(&replies, timeout)? else {
                    return Err("copy close mismatch".into());
                };
                output_release_seconds = seconds;
            }
            Ok(())
        })();
        // On any transport failure stop feeding, then join CPU consumers before
        // registered windows drop. No outstanding memcpy survives this scope.
        drop(commands);
        if let Some(copier) = copier {
            let copied = copier
                .join()
                .map_err(|_| "stream copy worker panicked".to_string())?;
            result.and(copied)
        } else {
            result
        }
    })?;
    let releasing = Instant::now();
    for (_, region) in &mut sources {
        region.unmap()?;
    }
    for window in &mut windows {
        window.unmap()?;
    }
    let unmap_seconds = releasing.elapsed().as_secs_f64();
    drop(sources);
    drop(windows);
    let releasing = Instant::now();
    drop(source);
    let source_release_seconds = releasing.elapsed().as_secs_f64();
    let closing = Instant::now();
    drop(connection);
    Ok(
        serde_json::json!({"owner":owner,"payload_bytes":config.owner_bytes(owner),"source_prepare_seconds":source_prepare_seconds,
        "setup_map_seconds":setup_map_seconds,"registration_count":registration_count,"registered_bytes":registered_bytes,
        "output_allocation_seconds":output_allocation_seconds,"output_release_seconds":output_release_seconds,
        "unmap_seconds":unmap_seconds,"source_release_seconds":source_release_seconds,"connection_close_seconds":closing.elapsed().as_secs_f64(),"rounds":rounds}),
    )
}

pub(crate) fn probe(
    endpoint: &str,
    receiving: bool,
    configuration: &str,
) -> Result<serde_json::Value> {
    require_rdma_tls()?;
    let config: Config = serde_json::from_str(configuration).map_err(|e| e.to_string())?;
    config.validate()?;
    let address = endpoint
        .strip_prefix("ucx://")
        .ok_or("expected ucx://host:port")?
        .to_socket_addrs()
        .map_err(|e| e.to_string())?
        .next()
        .ok_or("empty UCX address")?;
    let listener = if receiving {
        Some(TcpListener::bind(address).map_err(|e| e.to_string())?)
    } else {
        None
    };
    run(listener, address, config)
}

fn run(
    listener: Option<TcpListener>,
    address: SocketAddr,
    config: Config,
) -> Result<serde_json::Value> {
    if let Some(listener) = &listener {
        listener.set_nonblocking(true).map_err(|e| e.to_string())?;
    }
    let receiving = listener.is_some();
    let epoch = Instant::now();
    let setup = Instant::now();
    let copies = if receiving {
        config
            .copy_workers
            .map(crate::copy_executor::CopyExecutor::new)
            .transpose()?
    } else {
        None
    };
    if let Some(copies) = &copies {
        copies.run(|| ())?;
    }
    let copy_executor_setup_seconds = setup.elapsed().as_secs_f64();
    let timeout = Duration::from_secs(120);
    let parameters = Parameters {
        frame_bytes: config.window_bytes(),
        depth: config.owners,
        iterations: config.rounds,
        timeout,
        layout: registered::ReceiveLayout::default(),
        owners: config.owners,
    };
    let ready: Vec<_> = (0..config.rounds)
        .map(|_| StartGate::new(config.owners))
        .collect();
    let finished: Vec<_> = (0..config.rounds)
        .map(|_| StartGate::new(config.owners))
        .collect();
    let seen = Mutex::new(vec![false; config.owners]);
    let group = Group {
        config: &config,
        copies: copies.as_ref(),
        ready: &ready,
        finished: &finished,
        epoch,
        timeout,
    };
    let mut owners = thread::scope(|scope| -> Result<Vec<serde_json::Value>> {
        let mut handles = Vec::new();
        for id in 0..config.owners {
            let (group, listener, seen) = (&group, &listener, &seen);
            let spawned = thread::Builder::new()
                .name(format!("stream-io-{id}"))
                .spawn_scoped(scope, move || {
                    let result = catch_unwind(AssertUnwindSafe(|| {
                        let (connection, id) = if let Some(listener) = listener {
                            accept_owner(listener, &group.ready[0], seen, parameters)?
                        } else {
                            (connect_owner(address, id, parameters)?, id)
                        };
                        execute(connection, receiving, id, group)
                    }))
                    .unwrap_or_else(|_| Err("stream owner panicked".into()));
                    if result.is_err() {
                        for gate in group.ready.iter().chain(group.finished) {
                            gate.abort();
                        }
                    }
                    result
                });
            match spawned {
                Ok(handle) => handles.push(handle),
                Err(error) => {
                    for gate in ready.iter().chain(&finished) {
                        gate.abort();
                    }
                    return Err(error.to_string());
                }
            }
        }
        handles
            .into_iter()
            .map(|h| {
                h.join()
                    .unwrap_or_else(|_| Err("stream owner panicked".into()))
            })
            .collect()
    })?;
    // All owner/coordinator calls and their scoped copy work have joined.
    let shutdown = Instant::now();
    drop(copies);
    let copy_executor_shutdown_seconds = shutdown.elapsed().as_secs_f64();
    owners.sort_by_key(|v| v["owner"].as_u64().unwrap());
    let mut rounds = Vec::new();
    let payload_bytes = config.rows * config.columns * config.row_bytes;
    for round in 0..config.rounds {
        let start = owners
            .iter()
            .map(|o| o["rounds"][round]["start_ns"].as_u64().unwrap())
            .min()
            .unwrap();
        let end = owners
            .iter()
            .map(|o| o["rounds"][round]["end_ns"].as_u64().unwrap())
            .max()
            .unwrap();
        let seconds = (end - start) as f64 / 1e9;
        rounds.push(serde_json::json!({"round":round+1,"start_ns":start,"end_ns":end,"seconds":seconds,
            "payload_bytes":payload_bytes,"payload_gbps":payload_bytes as f64 * 8.0 / seconds / 1e9}));
    }
    Ok(
        serde_json::json!({"schema":"tq.registered-stream.v1","role":if receiving {"receiver"}else{"sender"},
        "mode":if config.packets.is_some(){"packet-replay"}else{"registered-stream"},
        "config":config,"receive_window_bytes":config.window_bytes()*config.slots*config.owners,
        "source_registered_bytes":if receiving {0}else{config.source_registration_budget()},"measurements":owners,"rounds":rounds,
        "source_registration_scope":"Simultaneous requested byte budget, not cumulative registrations or provider-pinned pages",
        "lifecycle_seconds":epoch.elapsed().as_secs_f64(),
        "copy_executor_workers":if receiving {config.copy_workers}else{None},
        "copy_executor_setup_seconds":copy_executor_setup_seconds,
        "copy_executor_shutdown_seconds":copy_executor_shutdown_seconds,
        "scope":if config.packets.is_some(){"Remote-only packet-shape replay; per-packet source registration and persistent receive windows. No output copy or local coflow. Header contents and source allocation layout are synthetic. Final window occupants verified, not all overwritten bytes; not KV API acceptance."}else{"Remote-only mechanism diagnostic; independent full source and optional permuted full output. Prepared source mappings, bounded double buffers, CPU copy and receiver-drain acknowledgement. Setup, validation, release separately reported; not KV API or theoretical bandwidth."}}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn replay_real_packet_sender_matches_variable_windows_and_owner_plans() {
        for active_poll in [None, Some(true)] {
            let config = Config {
                rows: 2,
                columns: 3,
                row_bytes: 4,
                message_bytes: 12,
                owners: 2,
                slots: 2,
                rounds: 2,
                copy_output: false,
                copy_workers: None,
                order: vec![0, 1],
                packets: Some(vec![vec![vec![2, 3, 5]], vec![vec![4, 7], vec![1, 9]]]),
                active_poll,
            };
            config.validate().unwrap();
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let address = listener.local_addr().unwrap();
            let peer = config.clone();
            let receiver = thread::spawn(move || run(Some(listener), address, peer));
            let sent = run(None, address, config).unwrap();
            let received = receiver.join().unwrap().unwrap();
            assert_eq!(sent["source_registered_bytes"], 17);
            for value in [&sent, &received] {
                assert_eq!(value["rounds"][1]["payload_bytes"], 24);
                assert_eq!(value["measurements"][0]["rounds"][1]["payload_messages"], 2);
                assert_eq!(value["measurements"][1]["rounds"][1]["payload_packets"], 2);
                assert_eq!(
                    value["measurements"][0]["rounds"][1]["values_verified"],
                    true
                );
            }
        }
    }

    #[test]
    fn stream_tail_windows_and_uneven_owners_preserve_all_output_across_rounds() {
        for (copy_output, copy_workers) in [(false, None), (true, None), (true, Some(4))] {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let address = listener.local_addr().unwrap();
            let config = Config {
                rows: 17,
                columns: 3,
                row_bytes: 131,
                message_bytes: 1024,
                owners: 2,
                slots: 2,
                rounds: 2,
                copy_output,
                copy_workers,
                order: (0..17).rev().collect(),
                packets: None,
                active_poll: None,
            };
            let peer = config.clone();
            let receiving = thread::spawn(move || run(Some(listener), address, peer));
            let sent = run(None, address, config).unwrap();
            let received = receiving.join().unwrap().unwrap();
            assert_eq!(sent["rounds"][1]["payload_bytes"], 17 * 3 * 131);
            assert_eq!(received["measurements"][0]["registration_count"], 2);
            assert_eq!(
                received["measurements"][1]["rounds"][1]["full_output_verified"],
                copy_output
            );
        }
    }
}
