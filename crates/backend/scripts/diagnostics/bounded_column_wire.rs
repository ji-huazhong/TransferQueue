// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

// Test-only wire bridge to the real Service and both existing transports.
use super::*;
use serde::{Deserialize, Serialize};
use std::{
    io::Read,
    sync::Mutex,
    time::{Duration, Instant},
};

#[derive(Deserialize, Serialize)]
#[serde(tag = "phase", rename_all = "snake_case", deny_unknown_fields)]
enum Command {
    Begin {
        request: Box<Request>,
        capacity: usize,
    },
    Part {
        token: String,
        first_field: usize,
    },
    Commit {
        token: String,
    },
    Abort {
        token: String,
    },
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Header {
    version: u32,
    op: String,
    command: Command,
}

struct Entry {
    deadline: Instant,
    group: Group,
    // Drop Group (frames, then payload credit) before metadata credit.
    _metadata: Permit,
}

pub(crate) struct Registry {
    payload: Arc<Budget>,
    metadata: Arc<Budget>,
    metadata_bytes: usize,
    frame_limit: usize,
    ttl: Duration,
    active: Mutex<BTreeMap<String, Entry>>,
}

impl Registry {
    fn new(
        bytes: usize,
        slots: usize,
        metadata_bytes: usize,
        frame_limit: usize,
        ttl: Duration,
    ) -> Result<Self> {
        if ttl.is_zero()
            || Instant::now().checked_add(ttl).is_none()
            || frame_limit == 0
            || frame_limit > protocol::MAX_BYTES / 2
        {
            return Err("invalid column group limits".into());
        }
        Ok(Self {
            payload: Budget::new(bytes, slots, 1.0)?,
            metadata: Budget::new(metadata_bytes, slots, 1.0)?,
            metadata_bytes,
            frame_limit,
            ttl,
            active: Mutex::new(BTreeMap::new()),
        })
    }

    pub(crate) fn expire(&self, now: Instant) {
        // No DMA can refer to these frames: transport only hands us fully
        // received immutable owners. Expiration never frees a receive target.
        self.active
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|_, entry| entry.deadline > now);
    }

    fn execute(
        &self,
        service: &Service,
        header: &[u8],
        payload: Vec<Frame>,
    ) -> Result<PreparedReply> {
        if header.len() > self.metadata_bytes {
            return Err("column group metadata exceeds budget".into());
        }
        let header: Header = rmp_serde::from_slice(header).map_err(|e| e.to_string())?;
        if header.version != protocol::VERSION || header.op != "column_put" {
            return Err("unsupported column group protocol".into());
        }
        self.expire(Instant::now());
        match header.command {
            Command::Begin { request, capacity } => {
                if !payload.is_empty() {
                    return Err("begin must precede payload".into());
                }
                let metadata_size = rmp_serde::to_vec_named(&request)
                    .map_err(|e| e.to_string())?
                    .len();
                let metadata = self
                    .metadata
                    .reserve(metadata_size, false)?
                    .ok_or("column group metadata budget exhausted")?;
                let layout = Layout::new(*request, capacity, self.frame_limit)?;
                if layout.rows.len() != 1 {
                    return Err("begin requires one bounded complete row group".into());
                }
                let group = layout.group(0, &self.payload)?;
                let mut random = [0u8; 16];
                std::fs::File::open("/dev/urandom")
                    .and_then(|mut f| f.read_exact(&mut random))
                    .map_err(|_| "could not create write token")?;
                let token: String = random.iter().map(|b| format!("{b:02x}")).collect();
                let mut active = self.active.lock().map_err(|_| "column groups poisoned")?;
                if active.contains_key(&token) {
                    return Err("column group token collision".into());
                }
                active.insert(
                    token.clone(),
                    Entry {
                        deadline: Instant::now() + self.ttl,
                        group,
                        _metadata: metadata,
                    },
                );
                Ok(protocol::reply(
                    Response {
                        data: token.into(),
                        ..Default::default()
                    },
                    vec![],
                )
                .into())
            }
            Command::Part { token, first_field } => {
                let mut active = self.active.lock().map_err(|_| "column groups poisoned")?;
                let entry = active
                    .get_mut(&token)
                    .ok_or("column group absent or expired")?;
                let result: Result<()> = (|| {
                    if payload.is_empty()
                        || first_field
                            .checked_add(payload.len())
                            .is_none_or(|end| end > entry.group.payload.len())
                    {
                        return Err("invalid column group fragment range".into());
                    }
                    for (offset, frame) in payload.into_iter().enumerate() {
                        entry.group.accept(first_field + offset, frame)?;
                    }
                    Ok(())
                })();
                if result.is_err() {
                    active.remove(&token); // Terminal error; never leave a partially accepted part.
                }
                result?;
                Ok(protocol::reply(Response::default(), vec![]).into())
            }
            Command::Commit { token } => {
                let entry = self
                    .active
                    .lock()
                    .map_err(|_| "column groups poisoned")?
                    .remove(&token)
                    .ok_or("column group absent or expired")?;
                if !payload.is_empty() {
                    return Err("commit cannot include payload".into());
                }
                // No registry lock spans the existing atomic installation.
                // Removing the token consumes it even on schema/coverage error.
                entry.group.commit(service)
            }
            Command::Abort { token } => {
                self.active
                    .lock()
                    .map_err(|_| "column groups poisoned")?
                    .remove(&token);
                if !payload.is_empty() {
                    return Err("abort cannot include payload".into());
                }
                Ok(protocol::reply(Response::default(), vec![]).into())
            }
        }
    }
}

pub(crate) fn handle(service: &Service, packet: &mut Vec<Frame>) -> Option<Result<PreparedReply>> {
    #[derive(Deserialize)]
    struct Marker {
        op: String,
    }
    let marker: Marker = rmp_serde::from_slice(packet.first()?).ok()?;
    if marker.op != "column_put" {
        return None;
    }
    Some((|| {
        let registry = service
            .column_groups
            .get()
            .ok_or("column group diagnostic not configured")?;
        let header = packet.remove(0);
        registry.execute(service, &header, std::mem::take(packet))
    })())
}

mod tests {
    include!("bounded_column_wire_tests.rs");
}

mod client_upload {
    include!("bounded_column_client.rs");
}
