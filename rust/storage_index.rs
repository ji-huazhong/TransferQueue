// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

use crate::{Result, protocol::Request};
use rmpv::Value;
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

pub struct Row {
    pub id: u64,
    pub unfinalized: BTreeSet<String>,
    pub tags: Value,
    pub schema: Arc<BTreeMap<String, (String, String)>>,
}

#[derive(Default)]
pub struct StorageIndex {
    pub rows: BTreeMap<String, Row>,
    next_id: u64,
}

impl StorageIndex {
    pub fn validate_put(&self, request: &Request) -> Result<()> {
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
        }
        Ok(())
    }

    pub fn publish(&mut self, request: &Request) -> Vec<u64> {
        // A batch gives every row the same field types. Share that immutable
        // description; partial updates detach only the row being changed.
        let schema = Arc::new(
            request
                .fields
                .iter()
                .map(|field| {
                    (
                        field.name.clone(),
                        (field.kind.clone(), field.dtype.clone()),
                    )
                })
                .collect::<BTreeMap<_, _>>(),
        );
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
                        unfinalized: BTreeSet::new(),
                        tags: Value::Map(vec![]),
                        schema: Arc::clone(&schema),
                    }
                });
                if !Arc::ptr_eq(&row.schema, &schema)
                    && schema
                        .iter()
                        .any(|(name, kind)| row.schema.get(name) != Some(kind))
                {
                    Arc::make_mut(&mut row.schema).extend(
                        schema
                            .iter()
                            .map(|(name, kind)| (name.clone(), kind.clone())),
                    );
                }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::Field;

    #[test]
    fn shared_batch_schema_preserves_partial_updates_tags_and_row_readiness() {
        let mut index = StorageIndex::default();
        let mut request = Request {
            keys: vec!["a".into(), "b".into(), "a".into()],
            fields: ["x", "y"]
                .into_iter()
                .map(|name| Field {
                    name: name.into(),
                    kind: "tensor".into(),
                    dtype: "uint8".into(),
                    sizes: vec![1; 3].into(),
                    shapes: vec![vec![]; 3].into(),
                })
                .collect(),
            finalize: true,
            ..Default::default()
        };
        assert_eq!(index.publish(&request), [0, 1, 0]);
        assert!(Arc::ptr_eq(
            &index.rows["a"].schema,
            &index.rows["b"].schema
        ));
        let original = Arc::clone(&index.rows["b"].schema);

        request.keys = vec!["a".into()];
        request.fields.truncate(1);
        request.fields[0].dtype = "uint16".into();
        request.fields[0].sizes = vec![2].into();
        request.fields[0].shapes = vec![vec![]].into();
        request.finalize = false;
        assert_eq!(index.publish(&request), [0]);
        assert_eq!(index.rows["a"].schema["x"].1, "uint16");
        assert_eq!(index.rows["a"].schema["y"].1, "uint8");
        assert_eq!(index.rows["a"].unfinalized, BTreeSet::from(["x".into()]));
        assert!(Arc::ptr_eq(&index.rows["b"].schema, &original));
        assert_eq!(original["x"].1, "uint8");
        assert!(index.rows["b"].unfinalized.is_empty());

        let updated = Arc::clone(&index.rows["a"].schema);
        request.finalize = true;
        index.publish(&request);
        assert!(index.rows["a"].unfinalized.is_empty());
        assert!(Arc::ptr_eq(&index.rows["a"].schema, &updated));
        request.fields.clear();
        request.tags = Some(vec![crate::protocol::map([("tag".into(), 7.into())])]);
        index.publish(&request);
        assert!(Arc::ptr_eq(&index.rows["a"].schema, &updated));
        assert_eq!(index.rows["a"].tags, request.tags.unwrap()[0]);
        assert_eq!(index.rows["b"].tags, Value::Map(vec![]));
    }
}
