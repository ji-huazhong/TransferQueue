// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

//! Diagnostic independent UCX owners, sharing only readiness/error state.
use super::super::probe_gate::StartGate;
use super::registered::{ProbeOwner, ReceiveLayout, execute_timed};
use super::*;
use std::{
    io::{Read, Write},
    panic::{AssertUnwindSafe, catch_unwind},
    sync::Mutex,
    time::Instant,
};

#[derive(Clone, Copy)]
pub(super) struct Parameters {
    pub(super) frame_bytes: usize,
    pub(super) depth: usize,
    pub(super) iterations: usize,
    pub(super) timeout: Duration,
    pub(super) layout: ReceiveLayout,
    pub(super) owners: usize,
}

// This diagnostic-only bootstrap identifies owners before UCX's ordinary
// address handshake. Accept order must never stand in for sender identity.
fn identity(id: usize, count: usize) -> [u8; 12] {
    let mut bytes = [0; 12];
    bytes[..4].copy_from_slice(b"TQG1");
    bytes[4..8].copy_from_slice(&(id as u32).to_le_bytes());
    bytes[8..].copy_from_slice(&(count as u32).to_le_bytes());
    bytes
}

pub(super) fn accept_owner(
    listener: &TcpListener,
    gate: &StartGate,
    seen: &Mutex<Vec<bool>>,
    parameters: Parameters,
) -> Result<(Connection, usize)> {
    let deadline = Instant::now() + parameters.timeout;
    let mut stream = loop {
        gate.check()?;
        match listener.accept() {
            Ok((stream, _)) => break stream,
            Err(error) if error.kind() == ErrorKind::WouldBlock && Instant::now() < deadline => {
                thread::sleep(Duration::from_millis(2));
            }
            Err(error) => return Err(format!("registered group accept: {error}")),
        }
    };
    stream
        .set_read_timeout(Some(parameters.timeout))
        .map_err(|e| e.to_string())?;
    let mut bytes = [0; 12];
    stream.read_exact(&mut bytes).map_err(|e| e.to_string())?;
    let id = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
    if id >= parameters.owners || bytes != identity(id, parameters.owners) {
        return Err("registered group peer identity mismatch".into());
    }
    {
        let mut seen = seen.lock().unwrap();
        if std::mem::replace(&mut seen[id], true) {
            return Err("registered group duplicate owner".into());
        }
    }
    Ok((Connection::handshake(stream, parameters.timeout, true)?, id))
}

pub(super) fn connect_owner(
    address: SocketAddr,
    id: usize,
    parameters: Parameters,
) -> Result<Connection> {
    let (channel, mut stream) = connect_prepared(address, parameters.timeout, Channel::open)?;
    stream
        .set_write_timeout(Some(parameters.timeout))
        .map_err(|e| e.to_string())?;
    stream
        .write_all(&identity(id, parameters.owners))
        .map_err(|e| e.to_string())?;
    Connection::finish_handshake(channel, stream, parameters.timeout, false, 0)
}

#[allow(clippy::too_many_arguments)] // Matches the internal diagnostic entrypoint.
pub(crate) fn probe(
    endpoint: &str,
    receiving: bool,
    frame_bytes: usize,
    depth: usize,
    iterations: usize,
    timeout_seconds: f64,
    layout: ReceiveLayout,
    owners: usize,
) -> Result<serde_json::Value> {
    require_rdma_tls()?;
    // Validate the TOTAL budget, not a multiplied per-owner allowance.
    registered::validate(frame_bytes, depth, iterations, timeout_seconds, layout)?;
    if !(1..=64).contains(&owners) || !depth.is_multiple_of(owners) || owners > depth {
        return Err("probe owners must be 1..64 and divide the total depth".into());
    }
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
    run(
        listener,
        address,
        Parameters {
            frame_bytes,
            depth,
            iterations,
            timeout: Duration::from_secs_f64(timeout_seconds),
            layout,
            owners,
        },
    )
}

fn run(
    listener: Option<TcpListener>,
    address: SocketAddr,
    parameters: Parameters,
) -> Result<serde_json::Value> {
    if let Some(listener) = &listener {
        listener.set_nonblocking(true).map_err(|e| e.to_string())?;
    }
    let receiving = listener.is_some();
    let gate = StartGate::new(parameters.owners);
    let finished = StartGate::new(parameters.owners);
    let seen = Mutex::new(vec![false; parameters.owners]);
    let epoch = Instant::now();
    let mut records = thread::scope(|scope| -> Result<Vec<serde_json::Value>> {
        let mut handles = Vec::new();
        let mut failure = None;
        for id in 0..parameters.owners {
            let (gate, finished, seen, listener) = (&gate, &finished, &seen, &listener);
            let spawned = thread::Builder::new()
                .name(format!("ucx-probe-{id}"))
                .spawn_scoped(scope, move || {
                    let result = catch_unwind(AssertUnwindSafe(|| {
                        gate.check()?;
                        let (connection, id) = if let Some(listener) = listener {
                            accept_owner(listener, gate, seen, parameters)?
                        } else {
                            (connect_owner(address, id, parameters)?, id)
                        };
                        execute_timed(
                            connection,
                            receiving,
                            parameters.frame_bytes,
                            parameters.depth / parameters.owners,
                            parameters.iterations,
                            parameters.layout,
                            Some(ProbeOwner {
                                gate,
                                finished,
                                epoch,
                                id,
                                count: parameters.owners,
                            }),
                        )
                    }))
                    .unwrap_or_else(|_| Err("registered probe owner panicked".into()));
                    if result.is_err() {
                        gate.abort();
                        finished.abort();
                    }
                    result
                });
            match spawned {
                Ok(handle) => handles.push(handle),
                Err(error) => {
                    gate.abort();
                    finished.abort();
                    failure = Some(error.to_string());
                    break;
                }
            }
        }
        let mut records = Vec::new();
        for handle in handles {
            match handle
                .join()
                .unwrap_or_else(|_| Err("registered probe owner panicked".into()))
            {
                Ok(record) => records.push(record),
                Err(error) => {
                    failure.get_or_insert(error);
                }
            }
        }
        if let Some(error) = failure {
            return Err(error);
        }
        Ok(records)
    })?;
    records.sort_unstable_by_key(|r| r["owner_id"].as_u64().unwrap());
    let start = records
        .iter()
        .map(|r| r["transfer_start_ns"].as_u64().unwrap())
        .min()
        .unwrap();
    let end = records
        .iter()
        .map(|r| r["transfer_end_ns"].as_u64().unwrap())
        .max()
        .unwrap();
    let seconds = (end - start) as f64 / 1e9;
    let window_bytes = parameters.frame_bytes * parameters.depth;
    let payload_bytes = window_bytes as u64 * parameters.iterations as u64;
    Ok(serde_json::json!({
        "schema": "tq.registered-transport-group.v1",
        "role": if receiving { "receiver" } else { "sender" },
        "owners": parameters.owners,
        "frame_bytes": parameters.frame_bytes, "depth": parameters.depth,
        "iterations": parameters.iterations, "window_bytes": window_bytes,
        "payload_bytes": payload_bytes, "transfer_seconds": seconds,
        "payload_gbps": payload_bytes as f64 * 8.0 / seconds / 1e9,
        "receive_segments_per_frame": parameters.layout.segments,
        "range_messages": parameters.layout.range_messages,
        "transfer_start_ns": start, "transfer_end_ns": end,
        "clock": "same-process-monotonic-relative-nanoseconds",
        "warmup_and_final_values_verified": true,
        "measurements": records,
        "scope": "Independent UCX contexts/threads; fixed total window. Sum payload divided by latest completion minus earliest start, including remote drain. Excludes registration, warm-up, validation and API copies. Not pure wire time."
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn concurrent_owners_verify_distinct_reordered_payloads_with_a_fixed_total_budget() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let parameters = Parameters {
            frame_bytes: 128 * 1024 + 7,
            depth: 4,
            iterations: 3,
            timeout: Duration::from_secs(10),
            layout: ReceiveLayout {
                segments: 7,
                range_messages: true,
            },
            owners: 2,
        };
        let server = thread::spawn(move || run(Some(listener), address, parameters));
        let sent = run(None, address, parameters).unwrap();
        let received = server.join().unwrap().unwrap();
        for result in [sent, received] {
            assert_eq!(result["payload_bytes"], (128 * 1024 + 7) * 4 * 3);
            assert_eq!(result["window_bytes"], (128 * 1024 + 7) * 4);
            let records = result["measurements"].as_array().unwrap();
            assert_eq!(records.len(), 2);
            for (id, record) in records.iter().enumerate() {
                assert_eq!(record["owner_id"], id);
                assert_eq!(record["depth"], 2);
                assert_eq!(record["warmup_and_final_values_verified"], true);
                assert!(
                    record["transfer_start_ns"].as_u64().unwrap()
                        < record["transfer_end_ns"].as_u64().unwrap()
                );
            }
        }
    }

    #[test]
    fn malformed_peer_identity_aborts_before_native_allocation() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let parameters = Parameters {
            frame_bytes: 1024,
            depth: 2,
            iterations: 1,
            timeout: Duration::from_secs(1),
            layout: ReceiveLayout::default(),
            owners: 2,
        };
        let server = thread::spawn(move || run(Some(listener), address, parameters));
        let mut peer = TcpStream::connect(address).unwrap();
        peer.write_all(&identity(2, 2)).unwrap();
        assert!(server.join().unwrap().is_err());
    }
}
