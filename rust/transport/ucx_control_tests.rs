// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

//! Real UCX TAG traffic; local-only transport overrides belong to the harness.
use super::*;

const TIMEOUT: Duration = Duration::from_secs(5);

#[allow(clippy::arc_with_non_send_sync)]
fn channels() -> [Arc<Channel>; 2] {
    let first = Arc::new(Channel::open().unwrap());
    let mut error = std::ptr::null();
    let second = Arc::new(Channel(
        NonNull::new(unsafe { tq_ucx_open_peer(first.as_ptr(), &mut error) }).unwrap(),
        false,
    ));
    for channel in [&first, &second] {
        let mut address = std::ptr::null_mut();
        let mut length = 0;
        check(unsafe {
            tq_ucx_address(
                channel.as_ptr(),
                &mut address,
                &mut length,
                std::ptr::null_mut(),
            )
        })
        .unwrap();
        check(unsafe {
            tq_ucx_set_send_tag(channel.as_ptr(), tq_ucx_receive_tag(channel.as_ptr()))
        })
        .unwrap();
        let status = unsafe { tq_ucx_connect(channel.as_ptr(), address, std::ptr::null_mut()) };
        unsafe { tq_ucx_release_address(channel.as_ptr(), address) };
        check(status).unwrap();
    }
    [first, second]
}

fn send(channel: &Channel, data: &[u8]) {
    check(unsafe {
        tq_ucx_send(
            channel.as_ptr(),
            data.as_ptr().cast(),
            data.len(),
            TIMEOUT.as_secs_f64(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    })
    .unwrap();
}

fn to_admission(response: &mut ResponseReceive, channel: &Channel, size: usize) {
    let layout = Layout::new(vec![size], vec![size]).unwrap();
    send(channel, &layout.counts());
    while matches!(response.phase, Phase::Counts(_)) {
        assert!(response.poll().unwrap().is_none());
    }
    send(channel, &layout.encoded_lengths());
    while matches!(response.phase, Phase::Lengths(_)) {
        assert!(response.poll().unwrap().is_none());
    }
    assert!(matches!(response.phase, Phase::Admission(n) if n == size));
}

fn take(response: &mut ResponseReceive) -> Message {
    loop {
        if let Some(message) = response.poll().unwrap() {
            return message;
        }
    }
}

#[test]
fn ready_peer_completes_while_other_peer_has_not_sent_counts() {
    let channels = channels();
    let budget = MetadataBudget::new();
    let slow = ResponseReceive::new(Arc::clone(&channels[0]), Rc::clone(&budget), TIMEOUT).unwrap();
    let fast = ResponseReceive::new(Arc::clone(&channels[1]), Rc::clone(&budget), TIMEOUT).unwrap();
    // Moving the states must not move any native-borrowed allocation/trace.
    let mut states = Box::new([slow, fast]);
    let input: Vec<_> = (0..128 * 1024 + 17).map(|i| (i % 251) as u8).collect();
    to_admission(&mut states[1], &channels[1], input.len());
    assert!(states[1].poll().unwrap().is_none());
    assert!(states[0].poll().unwrap().is_none());
    send(&channels[1], &input);
    let output = take(&mut states[1]);
    assert_eq!(&*output.bytes, input);
    assert_eq!(budget.used.get(), input.len());
    assert!(states[0].poll().unwrap().is_none());
    assert!(states[1].poll().err().unwrap().contains("consumed"));
    drop(output);
    assert_eq!(budget.used.get(), 0);
    to_admission(&mut states[0], &channels[0], 3);
    assert!(states[0].poll().unwrap().is_none());
    send(&channels[0], b"abc");
    assert_eq!(&*take(&mut states[0]).bytes, b"abc");
}

#[test]
fn delivered_body_retains_credit_and_delays_another_receive() {
    let channels = channels();
    let budget = Rc::new(MetadataBudget {
        capacity: 64,
        used: Cell::new(0),
    });
    let mut a =
        ResponseReceive::new(Arc::clone(&channels[0]), Rc::clone(&budget), TIMEOUT).unwrap();
    let mut b =
        ResponseReceive::new(Arc::clone(&channels[1]), Rc::clone(&budget), TIMEOUT).unwrap();
    to_admission(&mut a, &channels[0], 48);
    to_admission(&mut b, &channels[1], 48);
    assert!(a.poll().unwrap().is_none());
    assert!(b.poll().unwrap().is_none());
    assert!(matches!(b.phase, Phase::Admission(48)));
    assert_eq!(budget.used.get(), 48);
    send(&channels[0], &[7; 48]);
    let received = take(&mut a);
    assert!(b.poll().unwrap().is_none());
    assert!(matches!(b.phase, Phase::Admission(48)));
    drop(received);
    assert!(b.poll().unwrap().is_none());
    assert!(matches!(b.phase, Phase::Body(_, _)));
    send(&channels[1], &[9; 48]);
    assert_eq!(&*take(&mut b).bytes, &[9; 48]);
    assert_eq!(budget.used.get(), 0);
}

#[test]
fn malformed_counts_lengths_and_short_frames_poison_the_owner() {
    for case in 0..4 {
        let channels = channels();
        let budget = MetadataBudget::new();
        let mut a =
            ResponseReceive::new(Arc::clone(&channels[0]), Rc::clone(&budget), TIMEOUT).unwrap();
        let mut b =
            ResponseReceive::new(Arc::clone(&channels[1]), Rc::clone(&budget), TIMEOUT).unwrap();
        match case {
            0 => send(&channels[0], &[0; 16]),
            1 => send(&channels[0], &[0; 15]),
            _ => {
                send(
                    &channels[0],
                    &Layout::new(vec![0], vec![0]).unwrap().counts(),
                );
                while matches!(a.phase, Phase::Counts(_)) {
                    assert!(a.poll().unwrap().is_none());
                }
                let values = if case == 2 {
                    [protocol::MAX_BYTES as u64 + 1; 2]
                } else {
                    [3, 4]
                };
                let lengths: Vec<_> = values.into_iter().flat_map(u64::to_le_bytes).collect();
                send(&channels[0], &lengths);
            }
        }
        loop {
            if a.poll().is_err() {
                break;
            }
        }
        assert!(matches!(a.phase, Phase::Failed(_)));
        assert!(b.poll().is_err());
        assert_eq!(budget.used.get(), 0);
        drop(a);
        drop(b);
        // A fresh owner can still exchange data after the failed owner drains.
    }
}

#[test]
fn dropping_between_frames_or_during_body_drains_before_returning_credit() {
    for phase in 0..3 {
        let channels = channels();
        let budget = MetadataBudget::new();
        let mut a =
            ResponseReceive::new(Arc::clone(&channels[0]), Rc::clone(&budget), TIMEOUT).unwrap();
        let mut b =
            ResponseReceive::new(Arc::clone(&channels[1]), Rc::clone(&budget), TIMEOUT).unwrap();
        if phase > 0 {
            to_admission(&mut a, &channels[0], 32);
        }
        if phase == 2 {
            assert!(a.poll().unwrap().is_none());
            assert_eq!(budget.used.get(), 32);
        }
        drop(a);
        assert_eq!(budget.used.get(), 0);
        assert!(b.poll().is_err());
    }
}

#[test]
fn registered_receive_drains_on_unwind_and_keeps_its_original_deadline() {
    for unwind in [false, true] {
        let channels = channels();
        let mut region = registered::RegisteredRegion::owned(
            Arc::clone(&channels[0]),
            Arc::new(vec![7; 4096]),
            0..4096,
        )
        .unwrap();
        let buffer = region.send_buffer(0..4096).unwrap();
        // SAFETY: the registered allocation outlives the entire operation.
        let pending = unsafe {
            ReceiveOperation::new(
                Arc::clone(&channels[0]),
                &buffer,
                Duration::from_millis(20),
                1,
            )
        }
        .unwrap();
        if unwind {
            assert!(
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
                    let _pending = pending;
                    panic!("abandoned receive");
                }))
                .is_err()
            );
        } else {
            thread::sleep(Duration::from_millis(40));
            assert!(pending.wait().is_err());
        }
        region.bytes_mut().unwrap().fill(91);
        region.unmap().unwrap();
        assert!(region.shared_bytes().iter().all(|&byte| byte == 91));
    }
}

#[test]
fn one_deadline_covers_framing_body_and_credit_wait() {
    for body_posted in [false, true] {
        let channels = channels();
        let budget = MetadataBudget::new();
        let mut response =
            ResponseReceive::new(Arc::clone(&channels[0]), Rc::clone(&budget), TIMEOUT).unwrap();
        let original_deadline = response.deadline;
        to_admission(&mut response, &channels[0], 8);
        assert_eq!(response.deadline, original_deadline);
        let blocker = if body_posted {
            assert!(response.poll().unwrap().is_none());
            None
        } else {
            budget.acquire(protocol::MAX_BYTES)
        };
        response.deadline = Instant::now();
        assert!(response.poll().err().unwrap().contains("timeout"));
        assert!(matches!(response.phase, Phase::Failed(_)));
        drop(blocker);
        assert_eq!(budget.used.get(), 0);
    }
}

#[test]
fn response_reuses_channel_only_after_native_release() {
    let channels = channels();
    let budget = MetadataBudget::new();
    for input in [b"".as_slice(), b"error response", b"new exchange"] {
        let mut response =
            ResponseReceive::new(Arc::clone(&channels[0]), Rc::clone(&budget), TIMEOUT).unwrap();
        to_admission(&mut response, &channels[0], input.len());
        assert!(response.poll().unwrap().is_none());
        send(&channels[0], input);
        assert_eq!(&*take(&mut response).bytes, input);
    }
}

#[test]
fn incomplete_body_is_never_exposed_and_returns_its_credit() {
    let channels = channels();
    let budget = MetadataBudget::new();
    let mut response =
        ResponseReceive::new(Arc::clone(&channels[0]), Rc::clone(&budget), TIMEOUT).unwrap();
    to_admission(&mut response, &channels[0], 32);
    assert!(response.poll().unwrap().is_none());
    send(&channels[0], &[5; 31]);
    loop {
        match response.poll() {
            Ok(None) => {}
            Ok(Some(_)) => panic!("short body exposed as a complete descriptor"),
            Err(_) => break,
        }
    }
    assert_eq!(budget.used.get(), 0);
}
