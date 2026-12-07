// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

//! Immutable source ownership shared by the column transfers of one GET.
//! Registry lifetime is bounded by explicit release and the originating session.
#[cfg(any(feature = "ucx", test))]
use crate::protocol::{self, Response, ResponsePacket};
use crate::{
    Result,
    buffers::{Frame, contiguous_ranges},
    protocol::Request,
    simple_storage::ColumnReadLease,
};
#[cfg(any(feature = "ucx", test))]
use std::io::Read;
use std::{
    collections::BTreeMap,
    ops::Range,
    sync::{Arc, Mutex},
};

pub(crate) type RegistrationRanges = BTreeMap<usize, Vec<Range<usize>>>;

pub(crate) struct Snapshot {
    request: Box<Request>,
    columns: Vec<ColumnReadLease>,
    pub(crate) registrations: RegistrationRanges,
}

impl Snapshot {
    pub(crate) fn select(&self, request: &Request) -> Result<Vec<&ColumnReadLease>> {
        let rows = request
            .read_rows
            .clone()
            .unwrap_or(0..self.request.keys.len());
        if rows.is_empty()
            || self.request.keys.get(rows) != Some(request.keys.as_slice())
            || request.partition != self.request.partition
        {
            return Err("read snapshot partition or key order mismatch".into());
        }
        let names = request
            .select_fields
            .as_ref()
            .ok_or("snapshot read requires selected fields")?;
        if names.is_empty() {
            return Err("snapshot read requires selected fields".into());
        }
        let mut columns = Vec::with_capacity(names.len());
        for name in names {
            if columns
                .iter()
                .any(|c: &&ColumnReadLease| c.field.name == *name)
            {
                return Err("duplicate snapshot field".into());
            }
            columns.push(
                self.columns
                    .iter()
                    .find(|c| c.field.name == *name)
                    .ok_or("field is absent from read snapshot")?,
            );
        }
        Ok(columns)
    }
}

#[derive(Default)]
pub(crate) struct Registry {
    active: Mutex<BTreeMap<String, Arc<Snapshot>>>,
}

impl Registry {
    pub(crate) fn get(&self, request: &Request) -> Result<Arc<Snapshot>> {
        let token = request
            .read_lease
            .as_ref()
            .ok_or("missing read snapshot token")?;
        let snapshot = self
            .active
            .lock()
            .map_err(|_| "read snapshots poisoned")?
            .get(token)
            .cloned()
            .ok_or("read snapshot expired or released")?;
        snapshot.select(request)?;
        Ok(snapshot)
    }

    pub(crate) fn release(&self, request: &Request) -> Result<()> {
        let token = request
            .read_lease
            .as_ref()
            .ok_or("missing read snapshot token")?;
        let mut active = self.active.lock().map_err(|_| "read snapshots poisoned")?;
        if let Some(snapshot) = active.get(token)
            && snapshot.request.partition != request.partition
        {
            return Err("read snapshot partition mismatch".into());
        }
        active.remove(token);
        Ok(())
    }

    pub(crate) fn count(&self) -> Result<usize> {
        Ok(self
            .active
            .lock()
            .map_err(|_| "read snapshots poisoned")?
            .len())
    }
}

#[cfg(any(feature = "ucx", test))]
pub(crate) struct Session {
    registry: Arc<Registry>,
    tokens: Vec<String>,
}

#[cfg(any(feature = "ucx", test))]
impl Session {
    pub(crate) fn new(registry: Arc<Registry>) -> Self {
        Self {
            registry,
            tokens: vec![],
        }
    }

    pub(crate) fn begin(
        &mut self,
        request: Box<Request>,
        columns: Vec<ColumnReadLease>,
    ) -> Result<ResponsePacket> {
        let limit = std::env::var("TQ_UCX_READ_LEASES")
            .unwrap_or_else(|_| "64".into())
            .parse::<usize>()
            .map_err(|_| "invalid TQ_UCX_READ_LEASES")?;
        if limit == 0 {
            return Err("TQ_UCX_READ_LEASES must be positive".into());
        }
        let mut random = [0u8; 16];
        std::fs::File::open("/dev/urandom")
            .and_then(|mut f| f.read_exact(&mut random))
            .map_err(|_| "could not generate read snapshot token")?;
        let token: String = random.iter().map(|byte| format!("{byte:02x}")).collect();
        let mut response = Response {
            keys: request.keys.clone(),
            fields: columns.iter().map(|c| c.field.clone()).collect(),
            data: token.clone().into(),
            ..Default::default()
        };
        if request.compact_fields {
            response.compact();
        }
        let packet = protocol::reply(response, vec![]);
        protocol::validate_packet(&packet)?;
        // Keep one stable cover for the original GET's rows and projection.
        // Child column transfers map only covers containing their own ranges.
        let mut registrations = RegistrationRanges::new();
        for column in &columns {
            for frame in &column.ranges {
                let Frame::Shared { owner, range } = frame else {
                    return Err("read snapshot must retain its original slab".into());
                };
                registrations
                    .entry(Arc::as_ptr(owner) as usize)
                    .or_default()
                    .push(range.clone());
            }
        }
        for ranges in registrations.values_mut() {
            *ranges = contiguous_ranges(std::mem::take(ranges));
        }
        let mut active = self
            .registry
            .active
            .lock()
            .map_err(|_| "read snapshots poisoned")?;
        // Explicit releases can arrive on any pooled connection. Prune those
        // IDs here so the originating connection has bounded bookkeeping too.
        self.tokens.retain(|id| active.contains_key(id));
        if active.len() >= limit {
            return Err("active read snapshot limit reached".into());
        }
        if active.contains_key(&token) {
            return Err("read snapshot token collision".into());
        }
        active.insert(
            token.clone(),
            Arc::new(Snapshot {
                request,
                columns,
                registrations,
            }),
        );
        self.tokens.push(token);
        Ok(packet)
    }
}

#[cfg(any(feature = "ucx", test))]
impl Drop for Session {
    fn drop(&mut self) {
        // Recover poisoned bookkeeping for cleanup; children hold their own Arc
        // and registered slab ownership until ACK or endpoint close completes.
        let mut active = self
            .registry
            .active
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        for token in &self.tokens {
            active.remove(token);
        }
    }
}
