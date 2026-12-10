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
        let request: Option<Request> = packet
            .first()
            .and_then(|frame| rmp_serde::from_slice(frame).ok());
        if let Some(request) = &request
            && let Ok(mut metrics) = self.metrics.lock()
            && let Some(stats) = metrics.operation(&request.partition, &request.op)
        {
            stats.count += 1;
            stats.samples += request.keys.len() as u64;
        }
        RequestMetrics {
            service: self,
            request,
            started: Instant::now(),
        }
    }
}

impl RequestMetrics<'_> {
    pub(crate) fn finish<T, E>(self, result: &std::result::Result<T, E>) {
        if let Some(request) = self.request
            && let Ok(mut metrics) = self.service.metrics.lock()
        {
            metrics.record(
                &request.partition,
                &request.op,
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
    fn operation(&mut self, partition: &str, operation: &str) -> Option<&mut Stats> {
        let name = match operation {
            "put" => "PUT_DATA",
            "update" => "UPDATE_DATA",
            "get" | "get_rows" | "get_rma" | "get_rma_begin" => "GET_DATA",
            _ => return None,
        };
        Some(
            self.0
                .entry(partition.to_owned())
                .or_default()
                .entry(name)
                .or_default(),
        )
    }

    pub(super) fn record(&mut self, partition: &str, operation: &str, seconds: f64, failed: bool) {
        let Some(stats) = self.operation(partition, operation) else {
            return;
        };
        stats.errors += u64::from(failed);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arrivals_are_visible_before_the_handler_completes() {
        let service = Service::default();
        let request = Request {
            op: "get_rows".into(),
            partition: "unit".into(),
            keys: vec!["0".into()],
            ..Default::default()
        };
        let timer =
            service.request_metrics(&vec![rmp_serde::to_vec_named(&request).unwrap().into()]);
        {
            let metrics = service.metrics.lock().unwrap();
            let stats = &metrics.0["unit"]["GET_DATA"];
            assert_eq!((stats.count, stats.samples, stats.errors), (1, 1, 0));
            assert_eq!(stats.buckets.iter().sum::<u64>(), 0);
        }
        timer.finish(&Err::<(), String>("parser failed".into()));
        let metrics = service.metrics.lock().unwrap();
        let stats = &metrics.0["unit"]["GET_DATA"];
        assert_eq!((stats.count, stats.errors), (1, 1));
        assert_eq!(stats.buckets.iter().sum::<u64>(), 1);
    }
}
