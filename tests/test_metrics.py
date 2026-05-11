"""Tests for the metrics module."""

import time
from typing import List

import numpy as np
import pytest

from llm_perf_bench.metrics import MetricsCollector, PerformanceMetrics


class TestPerformanceMetrics:
    """Tests for PerformanceMetrics dataclass."""

    def test_default_values(self):
        """Test default values are zero/empty."""
        m = PerformanceMetrics()
        assert m.tokens_per_second == 0.0
        assert m.time_to_first_token == 0.0
        assert m.latency_percentiles == {}
        assert m.memory_peak == 0.0
        assert m.memory_current == 0.0
        assert m.num_prompt_tokens == 0
        assert m.num_generated_tokens == 0
        assert m.batch_size == 1
        assert m.total_time == 0.0
        assert m.latencies == []

    def test_to_dict(self):
        """Test serialization to dict."""
        m = PerformanceMetrics(
            tokens_per_second=10.5,
            time_to_first_token=0.05,
            latency_percentiles={"50": 0.01, "90": 0.02},
            memory_peak=1024 ** 3,  # 1 GB
            memory_current=512 ** 3,
            num_prompt_tokens=128,
            num_generated_tokens=512,
            batch_size=2,
            total_time=48.8,
            latencies=[0.01, 0.02, 0.015],
        )
        d = m.to_dict()
        assert d["tokens_per_second"] == 10.5
        assert d["time_to_first_token"] == 0.05
        assert d["latency_percentiles"]["50"] == 0.01
        assert d["memory_peak_mb"] == pytest.approx(1024.0)
        assert d["memory_current_mb"] == pytest.approx(128.0)
        assert d["batch_size"] == 2
        assert d["num_generated_tokens"] == 512
        assert d["latency_mean"] > 0

    def test_from_dict(self):
        """Test deserialization from dict."""
        d = {
            "tokens_per_second": 15.0,
            "time_to_first_token": 0.1,
            "latency_percentiles": {"50": 0.02},
            "memory_peak_mb": 2048.0,
            "memory_current_mb": 1024.0,
            "num_prompt_tokens": 256,
            "num_generated_tokens": 1024,
            "batch_size": 4,
            "total_time_seconds": 68.3,
            "latency_mean": 0.025,
            "latency_std": 0.005,
        }
        m = PerformanceMetrics.from_dict(d)
        assert m.tokens_per_second == 15.0
        assert m.time_to_first_token == 0.1
        assert m.latency_percentiles["50"] == 0.02
        assert m.memory_peak == 2048.0 * (1024 * 1024)
        assert m.memory_current == 1024.0 * (1024 * 1024)
        assert m.num_prompt_tokens == 256
        assert m.num_generated_tokens == 1024
        assert m.batch_size == 4

    def test_str_representation(self):
        """Test string representation contains key metrics."""
        m = PerformanceMetrics(
            tokens_per_second=42.5,
            time_to_first_token=0.025,
            latency_percentiles={"50": 0.01, "99": 0.05},
            memory_peak=500 * 1024 * 1024,
            num_generated_tokens=1000,
            total_time=23.5,
        )
        s = str(m)
        assert "42.50" in s
        assert "25.00" in s or "25,00" in s  # ms
        assert "500.0" in s  # MB


class TestMetricsCollector:
    """Tests for MetricsCollector class."""

    def test_record_lifecycle(self):
        """Test full collection lifecycle."""
        collector = MetricsCollector()
        collector.record_start(prompt_tokens=128, batch_size=2)
        collector.record_first_token()
        collector.record_step_latency(0.01)
        collector.record_step_latency(0.02)
        collector.record_step_latency(0.015)
        collector.record_end(generated_tokens=100)

        metrics = collector.compute()
        assert metrics.num_prompt_tokens == 128
        assert metrics.batch_size == 2
        assert metrics.num_generated_tokens == 100
        assert metrics.total_time > 0

    def test_time_to_first_token(self):
        """Test TTFT measurement."""
        collector = MetricsCollector()
        collector.record_start()
        time.sleep(0.01)
        collector.record_first_token()
        collector.record_end(generated_tokens=10)

        metrics = collector.compute()
        assert metrics.time_to_first_token >= 0.008  # Allow slight tolerance

    def test_step_latencies_recorded(self):
        """Test that per-step latencies are recorded."""
        collector = MetricsCollector()
        collector.record_start()

        latencies = [0.005, 0.007, 0.006, 0.008, 0.005,
                     0.006, 0.007, 0.009, 0.006, 0.007]
        for lat in latencies:
            collector.record_step_latency(lat)

        collector.record_end(generated_tokens=len(latencies))
        metrics = collector.compute()

        # Warmup (first 20% = 2) should be excluded
        assert len(metrics.latencies) == 8  # 10 - 2 warmup
        assert metrics.latency_percentiles != {}

    def test_compute_without_start_raises(self):
        """Test that compute without record_start raises."""
        collector = MetricsCollector()
        with pytest.raises(RuntimeError, match="record_start"):
            collector.compute()

    def test_set_memory_usage(self):
        """Test memory usage tracking."""
        collector = MetricsCollector()
        collector.record_start()
        collector.record_step_latency(0.01)
        collector.record_end(generated_tokens=10)
        collector.set_memory_usage(peak=1024 ** 3, current=512 ** 3)

        metrics = collector.compute()
        assert metrics.memory_peak == 1024 ** 3
        assert metrics.memory_current == 512 ** 3

    def test_detect_outliers(self):
        """Test outlier detection with known data."""
        latencies = [
            0.01, 0.012, 0.011, 0.013, 0.0105,
            0.0115, 0.05, 0.009, 0.0108, 0.0112,
        ]
        outliers = MetricsCollector.detect_outliers(latencies)
        # 0.05 should be an outlier
        assert 6 in outliers

    def test_detect_outliers_short_list(self):
        """Test outlier detection with too few samples."""
        outliers = MetricsCollector.detect_outliers([0.01, 0.02, 0.015])
        assert outliers == []

    def test_percentiles_computation(self):
        """Test that latency percentiles are computed correctly."""
        collector = MetricsCollector()
        collector.record_start()

        # Generate non-warmup latencies
        latencies = [0.005 + i * 0.001 for i in range(20)]
        for lat in latencies:
            collector.record_step_latency(lat)

        collector.record_end(generated_tokens=len(latencies))
        metrics = collector.compute()

        assert "50" in metrics.latency_percentiles
        assert "90" in metrics.latency_percentiles
        assert "95" in metrics.latency_percentiles
        assert "99" in metrics.latency_percentiles

        # P50 should be around the middle
        sorted_lats = sorted(metrics.latencies)
        mid_idx = len(sorted_lats) // 2
        expected_p50 = sorted_lats[mid_idx]
        assert abs(metrics.latency_percentiles["50"] - expected_p50) < 0.001
