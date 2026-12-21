# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from dataclasses import dataclass
from statistics import fmean
from typing import Any

from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.metrics import (
    KVConnectorPromMetrics,
    KVConnectorStats,
    PromMetric,
    PromMetricT,
)
from vllm.v1.metrics.utils import create_metric_per_engine

LOAD_GET_HISTOGRAM_BUCKETS = (
    1e-3,
    5e-3,
    1e-2,
    5e-2,
    1e-1,
    2e-1,
    3e-1,
    4e-1,
    5e-1,
    7.5e-1,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
)

LAYERWISE_LOOKUP_HISTOGRAM_BUCKETS = (
    1e-3,
    5e-3,
    1e-2,
    2.5e-2,
    5e-2,
    1e-1,
    2e-1,
    5e-1,
    1.0,
    2.0,
    5.0,
    10.0,
    30.0,
)

LAYERWISE_LOOKUP_DURATION_STAGES = ("total", "key_build", "backend", "reduce")
LAYERWISE_LOOKUP_COUNTERS = ("backend_calls", "physical_keys", "requests_hit", "requests_miss")


@dataclass
class AscendStoreKVConnectorStats(KVConnectorStats):
    """Serializable AscendStore connector metrics."""

    def reset(self) -> None:
        self.data.clear()

    def is_empty(self) -> bool:
        return not self.data

    def aggregate(self, other: KVConnectorStats) -> KVConnectorStats:
        if durations := other.data.get("load_get_duration_seconds"):
            self.data.setdefault("load_get_duration_seconds", []).extend(durations)
        if num_keys := other.data.get("load_get_keys"):
            self.data["load_get_keys"] = self.data.get("load_get_keys", 0) + num_keys
        if "delayed_release_requests" in other.data:
            self.data["delayed_release_requests"] = other.data["delayed_release_requests"]
            self.data["delayed_release_blocks"] = other.data["delayed_release_blocks"]
        for stage in LAYERWISE_LOOKUP_DURATION_STAGES:
            key = f"layerwise_lookup_{stage}_duration_seconds"
            if durations := other.data.get(key):
                self.data.setdefault(key, []).extend(durations)
        for counter in LAYERWISE_LOOKUP_COUNTERS:
            key = f"layerwise_lookup_{counter}"
            if key in other.data:
                self.data[key] = self.data.get(key, 0) + other.data[key]
        return self

    def reduce(self) -> dict[str, int | float]:
        reduced: dict[str, int | float] = {
            "ascend_store_delayed_release_requests": self.data.get("delayed_release_requests", 0),
            "ascend_store_delayed_release_blocks": self.data.get("delayed_release_blocks", 0),
        }
        if durations := self.data.get("load_get_duration_seconds"):
            reduced["ascend_store_load_get_count"] = len(durations)
            reduced["ascend_store_load_get_avg_ms"] = round(fmean(durations) * 1e3, 3)
            reduced["ascend_store_load_get_keys"] = self.data.get("load_get_keys", 0)
        if durations := self.data.get("layerwise_lookup_total_duration_seconds"):
            reduced["ascend_store_layerwise_lookup_count"] = len(durations)
            for stage in LAYERWISE_LOOKUP_DURATION_STAGES:
                stage_durations = self.data[f"layerwise_lookup_{stage}_duration_seconds"]
                reduced[f"ascend_store_layerwise_lookup_{stage}_avg_ms"] = round(fmean(stage_durations) * 1e3, 3)
            for counter in LAYERWISE_LOOKUP_COUNTERS:
                reduced[f"ascend_store_layerwise_lookup_{counter}"] = self.data.get(
                    f"layerwise_lookup_{counter}", 0
                )
        return reduced

    def record_operation(self, operation: str, duration_seconds: float, num_keys: int) -> None:
        if operation != "load_get":
            return
        self.data.setdefault("load_get_duration_seconds", []).append(duration_seconds)
        self.data["load_get_keys"] = self.data.get("load_get_keys", 0) + num_keys

    def record_layerwise_lookup(
        self,
        total_seconds: float,
        key_build_seconds: float,
        backend_seconds: float,
        reduce_seconds: float,
        backend_calls: int,
        physical_keys: int,
        hit: bool,
    ) -> None:
        durations = (total_seconds, key_build_seconds, backend_seconds, reduce_seconds)
        for stage, duration in zip(LAYERWISE_LOOKUP_DURATION_STAGES, durations):
            self.data.setdefault(f"layerwise_lookup_{stage}_duration_seconds", []).append(duration)
        self.data["layerwise_lookup_backend_calls"] = (
            self.data.get("layerwise_lookup_backend_calls", 0) + backend_calls
        )
        self.data["layerwise_lookup_physical_keys"] = (
            self.data.get("layerwise_lookup_physical_keys", 0) + physical_keys
        )
        self.data["layerwise_lookup_requests_hit"] = self.data.get("layerwise_lookup_requests_hit", 0) + int(hit)
        self.data["layerwise_lookup_requests_miss"] = self.data.get("layerwise_lookup_requests_miss", 0) + int(
            not hit
        )

    def set_delayed_release(self, num_requests: int, num_blocks: int) -> None:
        self.data["delayed_release_requests"] = num_requests
        self.data["delayed_release_blocks"] = num_blocks


class AscendStorePromMetrics(KVConnectorPromMetrics):
    def __init__(
        self,
        vllm_config: VllmConfig,
        metric_types: dict[type[PromMetric], type[PromMetricT]],
        labelnames: list[str],
        per_engine_labelvalues: dict[int, list[object]],
    ) -> None:
        super().__init__(vllm_config, metric_types, labelnames, per_engine_labelvalues)
        self._delayed_release_requests = create_metric_per_engine(
            self._gauge_cls(
                name="vllm:ascend_store_delayed_release_requests",
                documentation=(
                    "Number of finished requests whose KV cache block release is "
                    "delayed by an asynchronous AscendStore save."
                ),
                labelnames=labelnames,
            ),
            per_engine_labelvalues,
        )
        self._delayed_release_blocks = create_metric_per_engine(
            self._gauge_cls(
                name="vllm:ascend_store_delayed_release_blocks",
                documentation=(
                    "Number of KV cache block references retained for finished "
                    "requests while asynchronous AscendStore saves complete."
                ),
                labelnames=labelnames,
            ),
            per_engine_labelvalues,
        )
        self._load_get_duration = create_metric_per_engine(
            self._histogram_cls(
                name="vllm:ascend_store_load_get_duration_seconds",
                documentation="Histogram of per-worker non-layerwise AscendStore Backend.get duration.",
                buckets=LOAD_GET_HISTOGRAM_BUCKETS,
                labelnames=labelnames,
            ),
            per_engine_labelvalues,
        )
        self._load_get_keys = create_metric_per_engine(
            self._counter_cls(
                name="vllm:ascend_store_load_get_keys_total",
                documentation="Number of keys passed to completed AscendStore Backend.get calls.",
                labelnames=labelnames,
            ),
            per_engine_labelvalues,
        )
        self._layerwise_lookup_durations = {
            stage: create_metric_per_engine(
                self._histogram_cls(
                    name=f"vllm:ascend_store_layerwise_lookup_{stage}_duration_seconds",
                    documentation=f"Histogram of AscendStore layerwise lookup {stage} duration.",
                    buckets=LAYERWISE_LOOKUP_HISTOGRAM_BUCKETS,
                    labelnames=labelnames,
                ),
                per_engine_labelvalues,
            )
            for stage in LAYERWISE_LOOKUP_DURATION_STAGES
        }
        self._layerwise_lookup_backend_calls = create_metric_per_engine(
            self._counter_cls(
                name="vllm:ascend_store_layerwise_lookup_backend_calls_total",
                documentation="Number of backend calls made by AscendStore layerwise lookups.",
                labelnames=labelnames,
            ),
            per_engine_labelvalues,
        )
        self._layerwise_lookup_physical_keys = create_metric_per_engine(
            self._counter_cls(
                name="vllm:ascend_store_layerwise_lookup_physical_keys_total",
                documentation="Number of physical keys examined by AscendStore layerwise lookups.",
                labelnames=labelnames,
            ),
            per_engine_labelvalues,
        )
        self._layerwise_lookup_requests_hit = create_metric_per_engine(
            self._counter_cls(
                name="vllm:ascend_store_layerwise_lookup_requests_hit_total",
                documentation="Number of AscendStore layerwise lookup requests with a cache hit.",
                labelnames=labelnames,
            ),
            per_engine_labelvalues,
        )
        self._layerwise_lookup_requests_miss = create_metric_per_engine(
            self._counter_cls(
                name="vllm:ascend_store_layerwise_lookup_requests_miss_total",
                documentation="Number of AscendStore layerwise lookup requests with a cache miss.",
                labelnames=labelnames,
            ),
            per_engine_labelvalues,
        )

    def observe(self, transfer_stats_data: dict[str, Any], engine_idx: int = 0) -> None:
        metric = self._load_get_duration.get(engine_idx)
        if metric is not None:
            for duration in transfer_stats_data.get("load_get_duration_seconds", ()):
                metric.observe(duration)
        metric = self._load_get_keys.get(engine_idx)
        if metric is not None:
            metric.inc(transfer_stats_data.get("load_get_keys", 0))
        metric = self._delayed_release_requests.get(engine_idx)
        if metric is not None:
            if "delayed_release_requests" in transfer_stats_data:
                metric.set(transfer_stats_data["delayed_release_requests"])
        metric = self._delayed_release_blocks.get(engine_idx)
        if metric is not None:
            if "delayed_release_blocks" in transfer_stats_data:
                metric.set(transfer_stats_data["delayed_release_blocks"])
        for stage, metrics in self._layerwise_lookup_durations.items():
            metric = metrics.get(engine_idx)
            if metric is not None:
                for duration in transfer_stats_data.get(f"layerwise_lookup_{stage}_duration_seconds", ()):
                    metric.observe(duration)
        for counter in LAYERWISE_LOOKUP_COUNTERS:
            metrics = getattr(self, f"_layerwise_lookup_{counter}")
            metric = metrics.get(engine_idx)
            if metric is not None:
                metric.inc(transfer_stats_data.get(f"layerwise_lookup_{counter}", 0))
