"""Tests for the benchmark module."""

import json
import os
import tempfile

import pytest

from llm_perf_bench.backends import MockBackend
from llm_perf_bench.benchmark import BenchmarkResult, BenchmarkRunner
from llm_perf_bench.workloads import Workload


class TestBenchmarkResult:
    """Tests for BenchmarkResult dataclass."""

    def test_default_values(self):
        """Test default result values."""
        from llm_perf_bench.metrics import PerformanceMetrics

        result = BenchmarkResult(
            workload=Workload(),
            metrics=PerformanceMetrics(),
            backend_info={"backend": "mock", "model": "test"},
        )
        assert result.workload.batch_size == 1
        assert result.metrics.tokens_per_second == 0.0
        assert result.backend_info["backend"] == "mock"
        assert result.metadata == {}

    def test_to_dict(self):
        """Test serialization to dict."""
        from llm_perf_bench.metrics import PerformanceMetrics

        metrics = PerformanceMetrics(
            tokens_per_second=42.0,
            time_to_first_token=0.05,
        )
        result = BenchmarkResult(
            workload=Workload(batch_size=2, name="test"),
            metrics=metrics,
            backend_info={"backend": "mock"},
            system_info={"cpu_avg": 50.0},
            metadata={"git_hash": "abc123"},
        )
        d = result.to_dict()
        assert d["workload"]["batch_size"] == 2
        assert d["metrics"]["tokens_per_second"] == 42.0
        assert d["backend_info"]["backend"] == "mock"
        assert d["system_info"]["cpu_avg"] == 50.0
        assert d["metadata"]["git_hash"] == "abc123"

    def test_from_dict(self):
        """Test deserialization from dict."""
        data = {
            "workload": {"batch_size": 4, "prompt_length": 256, "name": "test"},
            "metrics": {"tokens_per_second": 100.0, "time_to_first_token": 0.02},
            "backend_info": {"backend": "mock"},
            "system_info": {},
            "timestamp": "2024-01-01T00:00:00",
            "metadata": {},
        }
        result = BenchmarkResult.from_dict(data)
        assert result.workload.batch_size == 4
        assert result.metrics.tokens_per_second == 100.0
        assert result.backend_info["backend"] == "mock"

    def test_str_representation(self):
        """Test string representation."""
        from llm_perf_bench.metrics import PerformanceMetrics

        metrics = PerformanceMetrics(
            tokens_per_second=50.0,
            time_to_first_token=0.01,
            latency_percentiles={"50": 0.005},
        )
        result = BenchmarkResult(
            workload=Workload(batch_size=1, name="test"),
            metrics=metrics,
            backend_info={},
        )
        s = str(result)
        assert "50.00" in s
        assert "10.0" in s  # 10ms TTFT


class TestBenchmarkRunner:
    """Tests for BenchmarkRunner."""

    def test_run_with_mock_backend(self):
        """Test full benchmark run with mock backend."""
        backend = MockBackend(
            base_latency_per_token=0.001,
            ttft_base=0.005,
        )
        workload = Workload(
            batch_size=1,
            prompt_length=32,
            gen_length=16,
            num_iterations=5,
            name="test",
        )
        runner = BenchmarkRunner(
            backend=backend,
            workload=workload,
            num_warmup=1,
        )
        result = runner.run()

        assert result.workload.name == "test"
        assert result.metrics.tokens_per_second > 0
        assert result.metrics.time_to_first_token > 0
        assert result.metrics.num_generated_tokens > 0
        assert result.metrics.total_time > 0
        assert "50" in result.metrics.latency_percentiles
        assert result.backend_info["backend"] == "MockBackend"

    def test_run_with_existing_loaded_model(self):
        """Test run with already-loaded model."""
        backend = MockBackend()
        backend.load_model()
        workload = Workload(
            batch_size=1,
            prompt_length=16,
            gen_length=8,
            num_iterations=3,
        )
        runner = BenchmarkRunner(backend=backend, workload=workload, num_warmup=0)
        result = runner.run()
        assert result.metrics.tokens_per_second > 0

    def test_cleanup(self):
        """Test cleanup unloads model."""
        backend = MockBackend()
        workload = Workload(num_iterations=2, gen_length=4)
        runner = BenchmarkRunner(backend=backend, workload=workload, num_warmup=0)
        runner.run()
        assert backend.is_loaded
        runner.cleanup()
        assert not backend.is_loaded

    def test_workload_propagation(self):
        """Test that workload params are used correctly."""
        backend = MockBackend(
            base_latency_per_token=0.001,
            ttft_base=0.005,
        )
        workload = Workload(
            batch_size=1,
            prompt_length=64,
            gen_length=32,
            num_iterations=5,
            name="propagation_test",
        )
        runner = BenchmarkRunner(backend=backend, workload=workload, num_warmup=1)
        result = runner.run()

        assert result.workload.prompt_length == 64
        assert result.workload.gen_length == 32
        assert result.workload.num_iterations == 5
        assert result.workload.batch_size == 1

    def test_benchmark_result_serialization_roundtrip(self, tmp_path):
        """Test that results can be serialized and deserialized."""
        backend = MockBackend(
            base_latency_per_token=0.001,
            ttft_base=0.005,
        )
        workload = Workload(
            batch_size=1,
            prompt_length=32,
            gen_length=16,
            num_iterations=2,
        )
        runner = BenchmarkRunner(backend=backend, workload=workload, num_warmup=0)
        result = runner.run()

        # Serialize to JSON
        json_path = tmp_path / "result.json"
        with open(json_path, "w") as f:
            json.dump(result.to_dict(), f, indent=2)

        # Deserialize
        with open(json_path, "r") as f:
            data = json.load(f)
        restored = BenchmarkResult.from_dict(data)

        assert restored.metrics.tokens_per_second == pytest.approx(
            result.metrics.tokens_per_second, rel=0.1
        )
        assert restored.workload.batch_size == result.workload.batch_size
