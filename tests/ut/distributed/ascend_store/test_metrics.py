# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from unittest.mock import MagicMock

from prometheus_client import Counter, Gauge, Histogram

import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector import AscendStoreConnector
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metrics import (
    LAYERWISE_LOOKUP_COUNTERS,
    LAYERWISE_LOOKUP_DURATION_STAGES,
    LAYERWISE_LOOKUP_HISTOGRAM_BUCKETS,
    LOAD_GET_HISTOGRAM_BUCKETS,
    AscendStoreKVConnectorStats,
    AscendStorePromMetrics,
)


class _MetricChild:
    def __init__(self):
        self.value = 0
        self.observed: list[float] = []

    def set(self, value):
        self.value = value

    def inc(self, value=1):
        self.value += value

    def observe(self, value):
        self.observed.append(value)


class _Metric:
    def __init__(self, *args, **kwargs):
        self.child = _MetricChild()
        self.child.kwargs = kwargs

    def labels(self, *args):
        return self.child


def test_stats_aggregate_and_reduce():
    first = AscendStoreKVConnectorStats()
    first.set_delayed_release(1, 2)
    first.record_operation("load_get", 0.01, 3)
    first.record_layerwise_lookup(0.1, 0.01, 0.07, 0.02, 2, 4, True)
    second = AscendStoreKVConnectorStats()
    second.set_delayed_release(2, 5)
    second.record_operation("load_get", 0.02, 5)
    second.record_layerwise_lookup(0.3, 0.03, 0.2, 0.07, 3, 6, False)

    first.aggregate(second)

    assert first.reduce() == {
        "ascend_store_delayed_release_requests": 2,
        "ascend_store_delayed_release_blocks": 5,
        "ascend_store_load_get_count": 2,
        "ascend_store_load_get_avg_ms": 15.0,
        "ascend_store_load_get_keys": 8,
        "ascend_store_layerwise_lookup_count": 2,
        "ascend_store_layerwise_lookup_total_avg_ms": 200.0,
        "ascend_store_layerwise_lookup_key_build_avg_ms": 20.0,
        "ascend_store_layerwise_lookup_backend_avg_ms": 135.0,
        "ascend_store_layerwise_lookup_reduce_avg_ms": 45.0,
        "ascend_store_layerwise_lookup_backend_calls": 5,
        "ascend_store_layerwise_lookup_physical_keys": 10,
        "ascend_store_layerwise_lookup_requests_hit": 1,
        "ascend_store_layerwise_lookup_requests_miss": 1,
    }


def test_stats_reset_clears_layerwise_lookup():
    stats = AscendStoreKVConnectorStats()
    stats.record_layerwise_lookup(0.1, 0.01, 0.07, 0.02, 2, 4, True)

    stats.reset()

    assert stats.is_empty()
    assert stats.reduce() == {
        "ascend_store_delayed_release_requests": 0,
        "ascend_store_delayed_release_blocks": 0,
    }


def test_prom_metrics_observe():
    metric_types = {Gauge: _Metric, Counter: _Metric, Histogram: _Metric}
    labelnames = ["model_name"]
    labelvalues = {0: ["test-model"]}
    ascend_store_prom = AscendStorePromMetrics(MagicMock(), metric_types, labelnames, labelvalues)
    ascend_store_prom.observe(
        {
            "delayed_release_requests": 2,
            "delayed_release_blocks": 5,
            "load_get_duration_seconds": [0.01, 0.02],
            "load_get_keys": 8,
            "layerwise_lookup_total_duration_seconds": [0.1, 0.3],
            "layerwise_lookup_key_build_duration_seconds": [0.01, 0.03],
            "layerwise_lookup_backend_duration_seconds": [0.07, 0.2],
            "layerwise_lookup_reduce_duration_seconds": [0.02, 0.07],
            "layerwise_lookup_backend_calls": 5,
            "layerwise_lookup_physical_keys": 10,
            "layerwise_lookup_requests_hit": 1,
            "layerwise_lookup_requests_miss": 1,
        }
    )

    assert ascend_store_prom._delayed_release_requests[0].value == 2
    assert ascend_store_prom._delayed_release_blocks[0].value == 5
    assert ascend_store_prom._load_get_duration[0].observed == [0.01, 0.02]
    assert ascend_store_prom._load_get_duration[0].kwargs["buckets"] == LOAD_GET_HISTOGRAM_BUCKETS
    assert ascend_store_prom._load_get_keys[0].value == 8
    expected_durations = {
        "total": [0.1, 0.3],
        "key_build": [0.01, 0.03],
        "backend": [0.07, 0.2],
        "reduce": [0.02, 0.07],
    }
    for stage in LAYERWISE_LOOKUP_DURATION_STAGES:
        metric = ascend_store_prom._layerwise_lookup_durations[stage][0]
        assert metric.observed == expected_durations[stage]
        assert metric.kwargs["name"] == f"vllm:ascend_store_layerwise_lookup_{stage}_duration_seconds"
        assert metric.kwargs["buckets"] == LAYERWISE_LOOKUP_HISTOGRAM_BUCKETS
        assert metric.kwargs["labelnames"] == labelnames
    assert LAYERWISE_LOOKUP_HISTOGRAM_BUCKETS[0] == 1e-3
    assert LAYERWISE_LOOKUP_HISTOGRAM_BUCKETS[-1] == 30.0
    expected_counts = {
        "backend_calls": 5,
        "physical_keys": 10,
        "requests_hit": 1,
        "requests_miss": 1,
    }
    for counter in LAYERWISE_LOOKUP_COUNTERS:
        metric = getattr(ascend_store_prom, f"_layerwise_lookup_{counter}")[0]
        assert metric.value == expected_counts[counter]
        assert metric.kwargs["name"] == f"vllm:ascend_store_layerwise_lookup_{counter}_total"
        assert metric.kwargs["labelnames"] == labelnames


def test_connector_stats_worker_priority_and_scheduler_forwarding():
    connector = object.__new__(AscendStoreConnector)
    connector._role = KVConnectorRole.SCHEDULER
    worker = MagicMock()
    scheduler = MagicMock()
    worker_stats = MagicMock()
    scheduler_stats = MagicMock()
    worker.get_stats.return_value = worker_stats
    scheduler.get_stats.return_value = scheduler_stats
    connector.connector_worker = worker
    connector.connector_scheduler = scheduler

    assert connector.get_kv_connector_stats() is worker_stats
    scheduler.get_stats.assert_not_called()

    connector.connector_worker = None
    assert connector.get_kv_connector_stats() is scheduler_stats
    scheduler.get_stats.assert_called_once_with()

    connector.connector_scheduler = object()
    assert connector.get_kv_connector_stats() is None
