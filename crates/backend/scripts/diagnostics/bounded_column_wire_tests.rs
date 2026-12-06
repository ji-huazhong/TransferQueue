// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::transport::{Connection, Server};

fn client_backend(backend: &str) -> &str {
    // The real listener selects its wire capability from this setting. A test
    // client must match it; ordinary UCX and direct RMA reject mismatched peers.
    if backend == "ucx" && crate::transport::direct_rma_enabled().unwrap() {
        "ucx-rma"
    } else {
        backend
    }
}

struct Fixture {
    service: Arc<Service>,
    server: Server,
    backend: String,
}

impl Fixture {
    fn new(backend: &str, ttl: Duration) -> Self {
        let service = Arc::new(Service::default());
        assert!(
            service
                .column_groups
                .set(Registry::new(32, 2, 65536, 16, ttl).unwrap())
                .is_ok()
        );
        let server = Server::with_service(backend, service.clone()).unwrap();
        Self {
            service,
            server,
            backend: client_backend(backend).into(),
        }
    }

    fn connect(&self) -> Connection {
        Connection::connect_with_window(
            &self.backend,
            &self.server.endpoint,
            Duration::from_secs(5),
            16,
        )
        .unwrap()
    }

    fn usage(&self) -> (usize, usize) {
        self.service
            .column_groups
            .get()
            .unwrap()
            .payload
            .usage()
            .unwrap()
    }

    fn assert_released(&self) {
        let registry = self.service.column_groups.get().unwrap();
        // Expiration drops Entry fields while holding active: its payload
        // permit can reach zero just before its metadata permit. Acquiring
        // this lock synchronizes with that complete cleanup; independently
        // sampling both budgets can observe a legitimate intermediate drop.
        // Do not add sleeps/retries or weaken either zero-usage assertion.
        let active = registry.active.lock().unwrap();
        assert_eq!(self.usage(), (0, 0));
        assert_eq!(registry.metadata.usage().unwrap(), (0, 0));
        assert!(active.is_empty());
    }
}

fn packet(command: Command, mut payload: Vec<Frame>) -> Vec<Frame> {
    payload.insert(
        0,
        rmp_serde::to_vec_named(&Header {
            version: protocol::VERSION,
            op: "column_put".into(),
            command,
        })
        .unwrap()
        .into(),
    );
    protocol::validate_packet(&payload).unwrap();
    payload
}

fn rpc(connection: &mut Connection, command: Command, payload: Vec<Frame>) -> Result<Response> {
    let frames = connection.call(packet(command, payload), None)?;
    let response: Response = rmp_serde::from_slice(&frames[0]).unwrap();
    if let Some(error) = &response.error {
        return Err(error.clone());
    }
    Ok(response)
}

fn begin(connection: &mut Connection, request: Request) -> String {
    rpc(
        connection,
        Command::Begin {
            request: Box::new(request),
            capacity: 16,
        },
        vec![],
    )
    .unwrap()
    .data
    .as_str()
    .unwrap()
    .to_owned()
}

fn ordinary(connection: &mut Connection, request: &Request, mut payload: Vec<Frame>) -> Vec<Frame> {
    payload.insert(0, rmp_serde::to_vec_named(request).unwrap().into());
    connection.call(payload, None).unwrap()
}

fn error(frames: &[Frame]) -> Option<String> {
    rmp_serde::from_slice::<Response>(&frames[0]).unwrap().error
}

fn assert_values(frames: &[Frame], a: u8, b: u8) {
    assert!(error(frames).is_none());
    assert_eq!(frames[1].as_ref(), &[a; 4]);
    assert_eq!(frames[2].as_ref(), &[b; 6]);
    assert!(frames[3].is_empty());
}

fn live_protocol(backend: &str) {
    let fixture = Fixture::new(backend, Duration::from_secs(30));
    let (mut a, mut b, mut c) = (fixture.connect(), fixture.connect(), fixture.connect());
    let mut original = request(&[vec![2; 2], vec![3; 2], vec![0; 2]]);
    assert!(
        error(&ordinary(
            &mut a,
            &original,
            vec![vec![1; 4].into(), vec![2; 6].into(), vec![].into()]
        ))
        .is_none()
    );
    let held = read(&fixture.service, &original); // Existing source lease must outlive replacement.
    let mut get = original.clone();
    get.op = "get".into();
    get.fields.clear();
    get.tags = None;
    original.tags = Some(vec![protocol::map([("version".into(), 2.into())]); 2]);
    let token = begin(&mut a, original.clone());
    assert_eq!(fixture.usage(), (16, 1));
    // Send out of field order and move across pooled connections. No connection
    // identity or worker assignment is used as storage transaction identity.
    rpc(
        &mut b,
        Command::Part {
            token: token.clone(),
            first_field: 1,
        },
        vec![vec![7; 6].into(), vec![].into()],
    )
    .unwrap();
    assert_values(&ordinary(&mut c, &get, vec![]), 1, 2);
    rpc(
        &mut c,
        Command::Part {
            token: token.clone(),
            first_field: 0,
        },
        vec![vec![6; 4].into()],
    )
    .unwrap();
    assert_values(&ordinary(&mut b, &get, vec![]), 1, 2);
    let committed = rpc(
        &mut b,
        Command::Commit {
            token: token.clone(),
        },
        vec![],
    )
    .unwrap();
    assert_eq!(committed.keys, original.keys);
    assert_eq!(committed.tags, original.tags.clone().unwrap());
    fixture.assert_released();
    assert_values(&ordinary(&mut a, &get, vec![]), 6, 7);
    assert_values(&held.into_frames(None).unwrap(), 1, 2);
    // The agreed public order: PUT ack -> GET -> CLEAR ack. Never overlap CLEAR
    // with an unfinished PUT or use that scenario to define a new API contract.
    let mut clear = get.clone();
    clear.op = "clear".into();
    assert!(error(&ordinary(&mut c, &clear, vec![])).is_none());
    assert!(error(&ordinary(&mut a, &get, vec![])).is_some());
    assert!(rpc(&mut a, Command::Commit { token }, vec![]).is_err());
    assert!(error(&ordinary(&mut a, &get, vec![])).is_some());
    fixture.assert_released();
}

fn live_failures(backend: &str) {
    let fixture = Fixture::new(backend, Duration::from_secs(30));
    let (mut a, mut b) = (fixture.connect(), fixture.connect());
    let original = request(&[vec![2; 2], vec![3; 2], vec![0; 2]]);
    for case in 0..6 {
        let token = begin(&mut a, original.clone());
        rpc(
            &mut b,
            Command::Part {
                token: token.clone(),
                first_field: 0,
            },
            vec![vec![1; 4].into()],
        )
        .unwrap();
        let result = match case {
            0 => rpc(
                &mut a,
                Command::Part {
                    token: token.clone(),
                    first_field: 0,
                },
                vec![vec![2; 4].into()],
            ),
            1 => rpc(
                &mut a,
                Command::Part {
                    token: token.clone(),
                    first_field: 1,
                },
                vec![vec![2; 5].into()],
            ),
            2 => rpc(
                &mut a,
                Command::Part {
                    token: token.clone(),
                    first_field: usize::MAX,
                },
                vec![vec![2; 6].into()],
            ),
            3 => rpc(
                &mut a,
                Command::Part {
                    token: token.clone(),
                    first_field: 1,
                },
                vec![],
            ),
            4 => rpc(
                &mut a,
                Command::Commit {
                    token: token.clone(),
                },
                vec![],
            ),
            _ => rpc(
                &mut a,
                Command::Commit {
                    token: token.clone(),
                },
                vec![vec![2; 6].into()],
            ),
        };
        assert!(result.is_err());
        fixture.assert_released();
        assert!(fixture.service.partitions.read().unwrap().is_empty());
        assert!(
            rpc(
                &mut b,
                Command::Part {
                    token: token.clone(),
                    first_field: 1
                },
                vec![vec![2; 6].into()]
            )
            .is_err()
        );
        assert!(
            rpc(
                &mut b,
                Command::Commit {
                    token: token.clone()
                },
                vec![]
            )
            .is_err()
        );
        rpc(
            &mut b,
            Command::Abort {
                token: token.clone(),
            },
            vec![],
        )
        .unwrap();
        rpc(&mut b, Command::Abort { token }, vec![]).unwrap();
    }
    // Every accepted begin holds credit even before its first data packet.
    let first = begin(&mut a, original.clone());
    let second = begin(&mut b, original.clone());
    assert_eq!(fixture.usage(), (32, 2));
    assert!(
        rpc(
            &mut a,
            Command::Begin {
                request: Box::new(original.clone()),
                capacity: 16
            },
            vec![]
        )
        .is_err()
    );
    assert_eq!(fixture.usage(), (32, 2));
    for token in [first, second] {
        rpc(&mut a, Command::Abort { token }, vec![]).unwrap();
    }
    fixture.assert_released();
    let mut invalid = original.clone();
    invalid.callback = Some(Value::Binary(vec![]));
    assert!(
        rpc(
            &mut a,
            Command::Begin {
                request: Box::new(invalid),
                capacity: 16
            },
            vec![]
        )
        .is_err()
    );
    assert!(
        rpc(
            &mut a,
            Command::Begin {
                request: Box::new(original),
                capacity: 16
            },
            vec![vec![0; 4].into()]
        )
        .is_err()
    );
    fixture.assert_released();
}

fn disconnect_cleanup(backend: &str) {
    let fixture = Fixture::new(backend, Duration::from_millis(100));
    let mut connection = fixture.connect();
    let token = begin(
        &mut connection,
        request(&[vec![2; 2], vec![3; 2], vec![0; 2]]),
    );
    drop(connection);
    // The accept/broker loop expires abandoned groups even with no new RPCs.
    // This test does not call Registry::expire while polling.
    let deadline = Instant::now() + Duration::from_secs(3);
    while fixture.usage() != (0, 0) && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(10));
    }
    fixture.assert_released();
    let mut another = fixture.connect();
    assert!(rpc(&mut another, Command::Commit { token }, vec![]).is_err());
    assert!(fixture.service.partitions.read().unwrap().is_empty());
}

fn multi_packet_group(backend: &str) {
    // Exercise a real group above the packet cap without changing that cap.
    let column_bytes = 96 * 1024 * 1024;
    let total = 3 * column_bytes;
    assert!(total > protocol::MAX_BYTES);
    let service = Arc::new(Service::default());
    assert!(
        service
            .column_groups
            .set(
                Registry::new(
                    total,
                    1,
                    65536,
                    protocol::MAX_BYTES / 2,
                    Duration::from_secs(30)
                )
                .unwrap()
            )
            .is_ok()
    );
    let server = Server::with_service(backend, service.clone()).unwrap();
    let mut connection = Connection::connect_with_window(
        client_backend(backend),
        &server.endpoint,
        Duration::from_secs(10),
        column_bytes,
    )
    .unwrap();
    let original = request(&vec![vec![column_bytes / 2; 2]; 3]);
    let response = rpc(
        &mut connection,
        Command::Begin {
            request: Box::new(original.clone()),
            capacity: total,
        },
        vec![],
    )
    .unwrap();
    let token = response.data.as_str().unwrap().to_owned();
    for field in 0..3 {
        rpc(
            &mut connection,
            Command::Part {
                token: token.clone(),
                first_field: field,
            },
            vec![vec![field as u8 + 1; column_bytes].into()],
        )
        .unwrap();
        assert!(service.partitions.read().unwrap().is_empty());
        assert_eq!(
            service
                .column_groups
                .get()
                .unwrap()
                .payload
                .usage()
                .unwrap(),
            (total, 1)
        );
    }
    rpc(&mut connection, Command::Commit { token }, vec![]).unwrap();
    assert_eq!(
        service
            .column_groups
            .get()
            .unwrap()
            .payload
            .usage()
            .unwrap(),
        (0, 0)
    );
    let partition = service.partitions.read().unwrap()["p"].clone();
    let usage = partition.read().unwrap().storage.usage();
    assert_eq!(usage.logical_payload_bytes, total);
    assert_eq!(usage.retained_payload_bytes, total);
    assert_eq!(usage.slabs, 3);
    for field in 0..3 {
        let mut get = original.clone();
        get.op = "get".into();
        get.fields.clear();
        get.tags = None;
        get.select_fields = Some(vec![format!("f{field}")]);
        let PreparedReply::Read { columns, .. } = service.dispatch(get.clone(), vec![]).unwrap()
        else {
            panic!()
        };
        assert_eq!(columns.len(), 1);
        assert_eq!(columns[0].ranges.len(), 1);
        let frames = ordinary(&mut connection, &get, vec![]);
        assert!(error(&frames).is_none());
        assert_eq!(frames[1].len(), column_bytes);
        assert!(frames[1].iter().all(|&byte| byte == field as u8 + 1));
    }
    let mut clear = original;
    clear.op = "clear".into();
    clear.fields.clear();
    clear.tags = None;
    assert!(error(&ordinary(&mut connection, &clear, vec![])).is_none());
    assert_eq!(
        partition
            .read()
            .unwrap()
            .storage
            .usage()
            .retained_payload_bytes,
        0
    );
}

#[test]
fn zmq_group_exceeds_packet_cap_without_exposing_partial_columns() {
    multi_packet_group("zmq");
}

#[cfg(feature = "ucx")]
#[test]
fn ucx_group_exceeds_packet_cap_without_exposing_partial_columns() {
    multi_packet_group("ucx");
}

#[test]
fn zmq_column_group_transport_contract() {
    live_protocol("zmq");
    live_failures("zmq");
    disconnect_cleanup("zmq");
}

#[cfg(feature = "ucx")]
#[test]
fn ucx_column_group_transport_contract() {
    live_protocol("ucx");
    live_failures("ucx");
    disconnect_cleanup("ucx");
}

#[test]
fn metadata_rejection_and_registry_drop_release_ownership() {
    let request = request(&[vec![2; 2], vec![3; 2], vec![0; 2]]);
    let service = Service::default();
    let registry = Registry::new(32, 2, 1, 16, Duration::from_secs(1)).unwrap();
    let mut frames = packet(
        Command::Begin {
            request: Box::new(request.clone()),
            capacity: 16,
        },
        vec![],
    );
    let header = frames.remove(0);
    assert!(registry.execute(&service, &header, frames).is_err());
    assert_eq!(registry.payload.usage().unwrap(), (0, 0));
    assert_eq!(registry.metadata.usage().unwrap(), (0, 0));
    let registry = Registry::new(32, 2, 65536, 16, Duration::from_secs(1)).unwrap();
    let frames = packet(
        Command::Begin {
            request: Box::new(request),
            capacity: 16,
        },
        vec![],
    );
    registry.execute(&service, &frames[0], vec![]).unwrap();
    let budget = registry.payload.clone();
    assert_eq!(budget.usage().unwrap(), (16, 1));
    drop(registry);
    assert_eq!(budget.usage().unwrap(), (0, 0));
}
