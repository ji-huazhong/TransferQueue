// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

//! Transport-only packet replay. Shares the real sender and registered receiver
//! calls, but omits storage_index, encoding, storage lookup and final output copy.
use super::*;

pub(super) fn execute(
    mut connection: Connection,
    receiving: bool,
    owner: usize,
    group: &Group<'_>,
) -> Result<serde_json::Value> {
    let config = group.config;
    let packets = &config.packets.as_ref().unwrap()[owner];
    let expected = serde_json::to_vec(config).map_err(|e| e.to_string())?;
    let mut bytes = if receiving {
        vec![0; expected.len()]
    } else {
        expected.clone()
    };
    control(&connection.channel, &mut bytes, receiving, group.timeout)?;
    if bytes != expected {
        return Err("packet replay configuration mismatch".into());
    }
    acknowledgement(&connection.channel, !receiving, group.timeout)?;
    // SAFETY: this diagnostic owns the channel exclusively until all requests
    // drain. No public API reads the probe's policy or changes its own channel.
    unsafe {
        tq_ucx_probe_set_active_poll(
            connection.channel.as_ptr(),
            i32::from(config.active_poll.unwrap_or(false)),
        );
    }
    let preparing = Instant::now();
    let source = if receiving {
        None
    } else {
        Some(Arc::new(
            (0..config.owner_bytes(owner))
                .map(|i| pattern(i) ^ (owner + 1) as u8)
                .collect::<Vec<_>>(),
        ))
    };
    let source_prepare_seconds = preparing.elapsed().as_secs_f64();
    // Fixture messages already represent the observed wire grouping. Disable
    // an additional coalescing pass; this only changes this diagnostic instance.
    connection.send_target = 0;
    let mut windows = Vec::new();
    let mut rounds = Vec::new();
    for round in 0..config.rounds {
        let mut context = trace::namespaced_context();
        context.0[2] = (round + 1) as u64;
        context.0[5] = owner as u64;
        let _context = trace::enter(context);
        group.ready[round].wait(group.timeout)?;
        acknowledgement(&connection.channel, !receiving, group.timeout)?;
        let started = Instant::now();
        let span = trace::Span::new("stream.round", config.owner_bytes(owner) as u64);
        let mut offset = 0;
        let mut last = vec![None; config.slots];
        for (packet_index, lengths) in packets.iter().enumerate() {
            group.ready[round].check()?;
            let mut packet_context = context;
            packet_context.0[3] = (packet_index + 1) as u64;
            packet_context.0[4] = (packet_index + 1) as u64;
            let _packet_context = trace::enter(packet_context);
            // Model request/response pacing on each owner without application
            // request decoding. This is one RC token, not an actual KV request.
            acknowledgement(&connection.channel, !receiving, group.timeout)?;
            let header_byte = pattern(packet_index) ^ (owner + round + 1) as u8;
            if receiving {
                let layout = connection
                    .receive_layout(group.timeout)?
                    .ok_or("packet replay layout timeout")?;
                if layout.wire != *lengths || layout.logical != *lengths {
                    return Err("packet replay wire shape mismatch".into());
                }
                let mut header = vec![0; lengths[0]];
                check(connection.receive_bytes(&mut header, group.timeout))?;
                if header.iter().any(|&b| b != header_byte) {
                    return Err("packet replay header mismatch".into());
                }
                if windows.is_empty() {
                    for _ in 0..config.slots {
                        windows.push(RegisteredRegion::owned(
                            Arc::clone(&connection.channel),
                            Arc::new(vec![0; config.window_bytes()]),
                            0..config.window_bytes(),
                        )?);
                    }
                }
                for (index, &length) in lengths.iter().skip(1).enumerate() {
                    // Like the API receive path, slot numbering restarts at
                    // each packet. No CPU lease survives this synchronous call.
                    let slot = index % config.slots;
                    windows[slot].bytes_mut()?;
                    let buffer = windows[slot].send_buffer(0..length)?;
                    let mut diagnostic = TransferTrace::new(1);
                    // SAFETY: the owned registration is live and exclusively
                    // writable; the C routine drains success/error/cancel.
                    let status = unsafe {
                        tq_ucx_recvv(
                            connection.channel.as_ptr(),
                            &buffer,
                            1,
                            group.timeout.as_secs_f64(),
                            diagnostic.frames_ptr(),
                            diagnostic.progress_ptr(),
                        )
                    };
                    diagnostic.emit_at(true, Some(0), [length], status, index + 1);
                    check(status)?;
                    last[slot] = Some((offset, length));
                    offset += length;
                }
            } else {
                let source = source.as_ref().unwrap();
                let mut frames = vec![Frame::Owned(vec![header_byte; lengths[0]])];
                for &length in lengths.iter().skip(1) {
                    frames.push(Frame::Shared {
                        owner: Arc::clone(source),
                        range: offset..offset + length,
                    });
                    offset += length;
                }
                // Real per-packet mapping, batched tag send, drain and unmap.
                // The source working set remains owned across both rounds.
                connection.send_frames(&frames)?;
            }
        }
        if offset != config.owner_bytes(owner) {
            return Err("packet replay incomplete byte coverage".into());
        }
        acknowledgement(&connection.channel, !receiving, group.timeout)?;
        let ended = Instant::now();
        span.finish(0);
        group.finished[round].wait(group.timeout)?;
        let verifying = Instant::now();
        if receiving {
            for (slot, range) in last.iter().enumerate() {
                if let Some((start, length)) = range {
                    let bytes = windows[slot].shared_bytes();
                    if bytes[..*length]
                        .iter()
                        .enumerate()
                        .any(|(i, &b)| b != pattern(start + i) ^ (owner + 1) as u8)
                    {
                        return Err("packet replay final window value mismatch".into());
                    }
                }
            }
        }
        let verification_seconds = verifying.elapsed().as_secs_f64();
        acknowledgement(&connection.channel, !receiving, group.timeout)?;
        rounds.push(serde_json::json!({"round":round+1,
            "start_ns":started.duration_since(group.epoch).as_nanos() as u64,
            "end_ns":ended.duration_since(group.epoch).as_nanos() as u64,
            "seconds":ended.duration_since(started).as_secs_f64(),
            "payload_bytes":offset,"payload_messages":packets.iter().map(|p| p.len()-1).sum::<usize>(),
            "payload_packets":packets.len(),"verification_seconds":verification_seconds,
            "values_verified":true,"full_output_verified":false,
            "verification_scope":"All headers/lengths/completions; final occupant of every receive slot. Overwritten payload bytes are not all scanned."}));
    }
    for window in &mut windows {
        window.unmap()?;
    }
    Ok(
        serde_json::json!({"owner":owner,"payload_bytes":config.owner_bytes(owner),
        "source_prepare_seconds":source_prepare_seconds,"rounds":rounds,
        "registration_count":if receiving {config.slots}else{packets.len()*config.rounds},
        "registration_mode":if receiving {"persistent-window"}else{"per-packet"}}),
    )
}
