// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

use crate::{Result, protocol::Request};
use rmpv::Value;
use std::collections::{BTreeMap, BTreeSet};

pub struct Row {
    pub id: u64,
    pub fields: BTreeSet<String>,
    pub unfinalized: BTreeSet<String>,
    pub tags: Value,
}

#[derive(Default)]
pub struct StorageIndex {
    pub rows: BTreeMap<String, Row>,
    pub schema: BTreeMap<String, (String, String)>,
    next_id: u64,
}

impl StorageIndex {
    pub fn validate_put(&self, request: &Request) -> Result<()> {
        let unique: BTreeSet<_> = request.keys.iter().collect();
        if unique.len() != request.keys.len() {
            return Err("duplicate keys".into());
        }
        if request.fields.is_empty() && request.tags.is_none() {
            return Err("put requires fields or tags".into());
        }
        if let Some(tags) = &request.tags
            && (tags.len() != request.keys.len() || tags.iter().any(|tag| !valid_tag(tag)))
        {
            return Err("tags must be one MessagePack string-keyed dict per key".into());
        }
        let mut names = BTreeSet::new();
        for field in &request.fields {
            if !names.insert(&field.name) || field.name.is_empty() {
                return Err("duplicate or empty field name".into());
            }
            if let Some((kind, dtype)) = self.schema.get(&field.name)
                && (kind != &field.kind || dtype != &field.dtype)
            {
                return Err(format!("schema conflict for {}", field.name));
            }
        }
        Ok(())
    }

    pub fn publish(&mut self, request: &Request) -> Vec<u64> {
        for field in &request.fields {
            self.schema.insert(
                field.name.clone(),
                (field.kind.clone(), field.dtype.clone()),
            );
        }
        request
            .keys
            .iter()
            .enumerate()
            .map(|(i, key)| {
                let row = self.rows.entry(key.clone()).or_insert_with(|| {
                    let id = self.next_id;
                    self.next_id += 1;
                    Row {
                        id,
                        fields: BTreeSet::new(),
                        unfinalized: BTreeSet::new(),
                        tags: Value::Map(vec![]),
                    }
                });
                row.fields
                    .extend(request.fields.iter().map(|f| f.name.clone()));
                for field in &request.fields {
                    if request.finalize {
                        row.unfinalized.remove(&field.name);
                    } else {
                        row.unfinalized.insert(field.name.clone());
                    }
                }
                if let Some(tags) = &request.tags {
                    row.tags = tags[i].clone();
                }
                row.id
            })
            .collect()
    }
}

fn valid_value(value: &Value) -> bool {
    match value {
        Value::Array(values) => values.iter().all(valid_value),
        Value::Map(_) => valid_tag(value),
        Value::Ext(_, _) => false,
        _ => true,
    }
}

fn valid_tag(value: &Value) -> bool {
    value
        .as_map()
        .is_some_and(|pairs| pairs.iter().all(|(k, v)| k.is_str() && valid_value(v)))
}
