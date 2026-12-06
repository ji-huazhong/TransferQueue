// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

use rmpv::Value;
use std::collections::BTreeMap;
use std::time::Instant;

use super::Service;
use crate::protocol::{Request, ResponsePacket};

pub(crate) struct RequestMetrics<'a> {
    service: &'a Service,
    request: Option<Request>,
    started: Instant,
}

impl Service {
    pub(crate) fn request_metrics(&self, packet: &ResponsePacket) -> RequestMetrics<'_> {
        RequestMetrics {
            service: self,
            request: packet
                .first()
                .and_then(|frame| rmp_serde::from_slice(frame).ok()),
            started: Instant::now(),
        }
    }
}

impl RequestMetrics<'_> {
    pub(crate) fn finish<T>(self, result: &crate::Result<T>) {
        if let Some(request) = self.request
            && let Ok(mut metrics) = self.service.metrics.lock()
        {
            metrics.record(
                &request.partition,
                &request.op,
                request.keys.len(),
                self.started.elapsed().as_secs_f64(),
                result.is_err(),
            );
        }
    }
}

const BOUNDS: [f64; 10] = [0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 5.0];

#[derive(Default)]
pub(super) struct Metrics(BTreeMap<String, BTreeMap<&'static str, Stats>>);

#[derive(Default)]
struct Stats {
    count: u64,
    errors: u64,
    samples: u64,
    seconds: f64,
    buckets: [u64; 11],
}

impl Metrics {
    pub(super) fn record(
        &mut self,
        partition: &str,
        operation: &str,
        samples: usize,
        seconds: f64,
        failed: bool,
    ) {
        let name = match operation {
            "put" => "PUT_DATA",
            "update" => "UPDATE_DATA",
            "get" | "get_rows" | "get_rma" | "get_rma_begin" => "GET_DATA",
            _ => return,
        };
        let stats = self
            .0
            .entry(partition.to_owned())
            .or_default()
            .entry(name)
            .or_default();
        stats.count += 1;
        stats.errors += u64::from(failed);
        stats.samples += samples as u64;
        stats.seconds += seconds;
        stats.buckets[BOUNDS.partition_point(|bound| *bound < seconds)] += 1;
    }

    pub(super) fn snapshot(&self, selected: &str) -> Value {
        let mut totals: BTreeMap<&str, Stats> = BTreeMap::new();
        for (partition, operations) in &self.0 {
            if !selected.is_empty() && partition != selected {
                continue;
            }
            for (operation, stats) in operations {
                let total = totals.entry(operation).or_default();
                total.count += stats.count;
                total.errors += stats.errors;
                total.samples += stats.samples;
                total.seconds += stats.seconds;
                for (sum, value) in total.buckets.iter_mut().zip(stats.buckets) {
                    *sum += value;
                }
            }
        }
        crate::protocol::map(totals.iter().map(|(name, stats)| {
            (
                (*name).to_owned(),
                crate::protocol::map([
                    ("count".into(), stats.count.into()),
                    ("errors".into(), stats.errors.into()),
                    ("samples".into(), stats.samples.into()),
                    ("seconds".into(), stats.seconds.into()),
                    (
                        "buckets".into(),
                        Value::Array(stats.buckets.iter().copied().map(Value::from).collect()),
                    ),
                ]),
            )
        }))
    }
}
