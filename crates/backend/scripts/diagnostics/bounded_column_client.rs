// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

// Test-only client bridge. Admission precedes copying; finish confirms the write commit.
use super::*;
use crate::{
    client,
    copy_executor::{CopyExecutor, CopyPlan},
};
use std::collections::VecDeque;

fn encode(command: Command, mut frames: Vec<Frame>) -> Result<Vec<Frame>> {
    let header = rmp_serde::to_vec_named(&Header {
        version: protocol::VERSION,
        op: "column_put".into(),
        command,
    })
    .map_err(|e| e.to_string())?;
    frames.insert(0, header.into());
    protocol::validate_packet(&frames)?;
    Ok(frames)
}

fn decode(frames: Vec<Frame>) -> Result<Response> {
    protocol::validate_packet(&frames)?;
    if frames.len() != 1 {
        return Err("column upload response contains unexpected payload".into());
    }
    let response: Response = rmp_serde::from_slice(&frames[0]).map_err(|e| e.to_string())?;
    if let Some(error) = &response.error {
        return Err(error.clone());
    }
    Ok(response)
}

/// No input borrow, pointer or Python object survives snapshot(). Methods that
/// wait or destroy an upload must run outside the GIL, like existing PutRun.
struct Upload {
    pending: VecDeque<client::PendingReply>,
    peer: Arc<client::Client>,
    token: Option<String>,
    request: Request,
    lengths: Vec<usize>,
    capacity: usize,
    submitted: bool,
    failure: Option<String>,
    // Transport tickets and explicit cancellation finish before credit drops.
    _permit: Permit,
}

impl Upload {
    fn begin(
        peer: Arc<client::Client>,
        request: Request,
        capacity: usize,
        frame_limit: usize,
        budget: &Arc<Budget>,
    ) -> Result<Self> {
        let layout = Layout::new(request.clone(), capacity, frame_limit)?;
        if layout.rows.len() != 1 {
            return Err("client upload requires one bounded complete row group".into());
        }
        let lengths = request
            .fields
            .iter()
            .map(|field| field.validate_rows(request.keys.len()))
            .collect::<Result<Vec<_>>>()?;
        let permit = budget
            .reserve(capacity, false)?
            .ok_or("client column upload budget exhausted")?;
        let response = decode(
            peer.submit(encode(
                Command::Begin {
                    request: Box::new(request.clone()),
                    capacity,
                },
                vec![],
            )?)?
            .wait_frames()?,
        )?;
        let token = response
            .data
            .as_str()
            .filter(|token| token.len() == 32 && token.bytes().all(|b| b.is_ascii_hexdigit()))
            .ok_or("invalid column upload token")?
            .to_owned();
        Ok(Self {
            pending: VecDeque::new(),
            peer,
            token: Some(token),
            request,
            lengths,
            capacity,
            submitted: false,
            failure: None,
            _permit: permit,
        })
    }

    /// Copy only while the caller protects all source slices. The same existing
    /// CPU executor joins every task before this method returns owned Frames.
    fn snapshot(&self, sources: &[&[u8]], copies: &CopyExecutor) -> Result<Vec<Frame>> {
        if sources.len() != self.lengths.len()
            || sources
                .iter()
                .zip(&self.lengths)
                .any(|(bytes, length)| bytes.len() != *length)
        {
            return Err("column upload snapshot lengths differ".into());
        }
        let plan = CopyPlan::new(sources.to_vec())?;
        let mut bytes = self.peer.payload_buffer(plan.len());
        if bytes.capacity() > self.capacity {
            // The ordinary cache may return a larger size class. Do not charge
            // only length, enlarge credit under a borrow, or retain that excess.
            drop(bytes);
            bytes = Vec::new();
            bytes
                .try_reserve_exact(plan.len())
                .map_err(|e| e.to_string())?;
        }
        let mut data = [bytes];
        copies.copy_owned(&mut data, &[plan], "column_put.snapshot")?;
        Frame::split_payload(std::mem::take(&mut data[0]), &self.lengths)
    }

    fn submit(&mut self, payload: Vec<Frame>, part_payload_limit: usize) -> Result<()> {
        if self.submitted || self.failure.is_some() {
            return Err("column upload payload already submitted or rejected".into());
        }
        self.submitted = true;
        let result = self.submit_parts(payload, part_payload_limit);
        if let Err(error) = &result {
            self.failure.get_or_insert(error.clone());
        }
        result
    }

    fn submit_parts(&mut self, payload: Vec<Frame>, part_payload_limit: usize) -> Result<()> {
        if part_payload_limit == 0
            || part_payload_limit > protocol::MAX_BYTES / 2
            || payload.len() != self.lengths.len()
        {
            return Err("invalid column upload part limit or field count".into());
        }
        let mut owners = std::collections::HashSet::new();
        let mut retained = 0usize;
        for (frame, &length) in payload.iter().zip(&self.lengths) {
            if frame.len() != length || length > part_payload_limit {
                return Err("column upload field exceeds part limit or schema".into());
            }
            let fresh = match frame {
                Frame::Owned(bytes) => Some(bytes.capacity()),
                Frame::Shared { owner, .. } => owners
                    .insert(Arc::as_ptr(owner) as usize)
                    .then_some(owner.capacity()),
            };
            if let Some(bytes) = fresh {
                retained = retained
                    .checked_add(bytes)
                    .ok_or("upload capacity overflow")?;
                if retained > self.capacity {
                    return Err("upload retained capacity exceeded".into());
                }
            }
        }
        let token = self.token.as_ref().ok_or("column upload is closed")?;
        let mut parts = vec![];
        let (mut first, mut bytes, mut frames) = (0, 0, vec![]);
        for (index, frame) in payload.into_iter().enumerate() {
            if !frames.is_empty() && frame.len() > part_payload_limit - bytes {
                parts.push(encode(
                    Command::Part {
                        token: token.clone(),
                        first_field: first,
                    },
                    frames,
                )?);
                first = index;
                bytes = 0;
                frames = vec![];
            }
            bytes += frame.len();
            frames.push(frame);
        }
        parts.push(encode(
            Command::Part {
                token: token.clone(),
                first_field: first,
            },
            frames,
        )?);
        // Validate all packets before any submission. All owners stay within one
        // group permit; the existing client also bounds queued/active RPC jobs.
        for part in parts {
            self.pending.push_back(self.peer.submit(part)?);
        }
        Ok(())
    }

    fn drain(&mut self) -> Result<()> {
        while let Some(pending) = self.pending.pop_front() {
            if let Err(failure) = pending.wait_frames().and_then(decode) {
                self.failure.get_or_insert(failure);
            }
        }
        // Persist the first failure across incremental drains. A scheduler
        // consuming responses early must never make a failed group committable.
        self.failure.clone().map_or(Ok(()), Err)
    }

    fn discard(&mut self) -> Result<()> {
        // Even cancellation never races a submitted Part. Drain before Abort so
        // its confirmation cannot precede a late payload from our own pool.
        let _ = self.drain();
        let Some(token) = self.token.take() else {
            return Ok(());
        };
        decode(
            self.peer
                .submit(encode(Command::Abort { token }, vec![])?)?
                .wait_frames()?,
        )
        .map(|_| ())
    }

    fn abort(mut self) -> Result<()> {
        self.discard()
    }

    fn finish(mut self) -> Result<Response> {
        let result = (|| {
            self.drain()?;
            if !self.submitted {
                return Err("column upload has no complete submission".into());
            }
            let token = self
                .token
                .as_ref()
                .ok_or("column upload is closed")?
                .clone();
            let response = decode(
                self.peer
                    .submit(encode(Command::Commit { token }, vec![])?)?
                    .wait_frames()?,
            )?;
            if response.keys != self.request.keys
                || response.tags.len() != self.request.keys.len()
                || response
                    .data
                    .as_array()
                    .is_none_or(|names| names.iter().any(|name| name.as_str().is_none()))
            {
                return Err("invalid column upload completion metadata".into());
            }
            self.token.take();
            Ok(response)
        })();
        if result.is_err() {
            // Never replay Commit. A lost response remains ambiguous, as with
            // ordinary PUT; Abort only removes any uncommitted private group.
            if self.discard().is_err() {
                return Err(format!(
                    "{}; column group cancellation unconfirmed",
                    result.err().unwrap()
                ));
            }
        }
        result
    }
}

impl Drop for Upload {
    fn drop(&mut self) {
        // Unexpected caller exit drains without ever installing a group. Lost
        // Abort responses are left to the server's nonrenewable expiry timer.
        let _ = self.discard();
    }
}

mod tests {
    include!("bounded_column_client_tests.rs");
}
