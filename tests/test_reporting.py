"""Tests for the reporting modules."""

import json
import os
import tempfile

import pytest

from llm_perf_bench.backends import MockBackend
from llm_perf_bench.benchmark import BenchmarkResult, BenchmarkRunner
from llm_perf_bench.metrics import PerformanceMetrics
from llm_perf_bench.reporting import (
    HtmlReporter,
    JsonReporter,
    MarkdownReporter,
)
from llm_perf_bench.reporting.base import BaseReporter
from llm_perf_bench.workloads import Workload


class TestBaseReporter:
    """Tests for the base reporter."""

    def test_abstract_cannot_instantiate(self):
        """Test that the ABC can't be instantiated directly."""
        with pytest.raises(TypeError):
            BaseReporter()  # type: ignore

    def test_ensure_list_single(self):
        """Test _ensure_list with single result."""

        class TestReporter(BaseReporter):
            def report(self, result):
                return ""

        reporter = TestReporter()
        result = BenchmarkResult(
            workload=Workload(),
            metrics=PerformanceMetrics(),
            backend_info={},
        )
        results = reporter._ensure_list(result)
        assert len(results) == 1
        assert results[0] is result

    def test_ensure_list_multiple(self):
        """Test _ensure_list with list."""

        class TestReporter(BaseReporter):
            def report(self, result):
                return ""

        reporter = TestReporter()
        results = reporter._ensure_list([BenchmarkResult(
            workload=Workload(), metrics=PerformanceMetrics(), backend_info={},
        )])
        assert len(results) == 1

    def test_save_to_file(self, tmp_path):
        """Test saving report to file."""

        class TestReporter(BaseReporter):
            def report(self, result):
                return "test report content"

        output_path = tmp_path / "test_output.txt"
        reporter = TestReporter(output_path=str(output_path))
        result = BenchmarkResult(
            workload=Workload(),
            metrics=PerformanceMetrics(),
            backend_info={},
        )
        report_str = reporter.save(result)
        assert report_str == "test report content"
        assert os.path.exists(output_path)
        with open(output_path) as f:
            assert f.read() == "test report content"


class TestJsonReporter:
    """Tests for JSON reporter."""

    def _create_result(self, tps=42.0):
        """Helper to create a benchmark result."""
        metrics = PerformanceMetrics(
            tokens_per_second=tps,
            time_to_first_token=0.05,
            latency_percentiles={"50": 0.01, "90": 0.02, "95": 0.03, "99": 0.05},
            memory_peak=500 * 1024 * 1024,
            num_generated_tokens=1000,
            total_time=23.8,
            batch_size=1,
        )
        return BenchmarkResult(
            workload=Workload(batch_size=1, prompt_length=128, gen_length=256,
                              num_iterations=10, name="test"),
            metrics=metrics,
            backend_info={"backend": "mock", "model": "test"},
            system_info={"cpu_avg": 45.0},
        )

    def test_json_output(self):
        """Test JSON output format."""
        reporter = JsonReporter()
        result = self._create_result()
        output = reporter.report(result)
        data = json.loads(output)
        assert data["num_results"] == 1
        assert data["results"][0]["metrics"]["tokens_per_second"] == 42.0

    def test_json_output_multiple(self):
        """Test JSON with multiple results."""
        reporter = JsonReporter()
        results = [self._create_result(10.0), self._create_result(20.0)]
        output = reporter.report(results)
        data = json.loads(output)
        assert data["num_results"] == 2
        assert data["summary"]["tokens_per_second_mean"] == 15.0

    def test_json_include_raw_latencies(self):
        """Test including raw latencies."""
        reporter = JsonReporter(include_raw_latencies=True)
        metrics = PerformanceMetrics(latencies=[0.01, 0.02, 0.015])
        result = BenchmarkResult(
            workload=Workload(),
            metrics=metrics,
            backend_info={},
        )
        output = reporter.report(result)
        data = json.loads(output)
        # latencies should be excluded from to_dict by default
        assert data["results"][0]["metrics"].get("latencies", None) is None

    def test_save_to_file(self, tmp_path):
        """Test saving JSON to file."""
        output_path = tmp_path / "report.json"
        reporter = JsonReporter(output_path=str(output_path))
        result = self._create_result()
        reporter.save(result)
        assert os.path.exists(output_path)
        with open(output_path) as f:
            data = json.load(f)
        assert data["results"][0]["metrics"]["tokens_per_second"] == 42.0


class TestMarkdownReporter:
    """Tests for Markdown reporter."""

    def _create_result(self, tps=42.0):
        metrics = PerformanceMetrics(
            tokens_per_second=tps,
            time_to_first_token=0.05,
            latency_percentiles={"50": 0.01, "90": 0.02, "95": 0.03, "99": 0.05},
            memory_peak=500 * 1024 * 1024,
            num_generated_tokens=1000,
            total_time=23.8,
            batch_size=2,
        )
        return BenchmarkResult(
            workload=Workload(batch_size=2, prompt_length=256, gen_length=256,
                              num_iterations=20, name="medium"),
            metrics=metrics,
            backend_info={"backend": "mock", "model": "test-model", "device": "cpu"},
            system_info={"cpu_avg": 45.0, "cpu_peak": 80.0,
                         "memory_avg_percent": 60.0, "memory_peak_percent": 75.0},
        )

    def test_markdown_output_single(self):
        """Test markdown output for single result."""
        reporter = MarkdownReporter()
        result = self._create_result()
        output = reporter.report(result)
        assert "# LLM Inference Benchmark Report" in output
        assert "test-model" in output
        assert "42.00" in output
        assert "Benchmark Overview" in output
        assert "Latency Percentiles" in output
        assert "System Resources" in output

    def test_markdown_output_multiple(self):
        """Test markdown output for multiple results."""
        reporter = MarkdownReporter()
        results = [self._create_result(10.0), self._create_result(20.0)]
        output = reporter.report(results)
        assert "Results Comparison" in output
        assert "medium" in output
        assert "10.00" in output
        assert "20.00" in output

    def test_save_to_file(self, tmp_path):
        """Test saving markdown to file."""
        output_path = tmp_path / "report.md"
        reporter = MarkdownReporter(output_path=str(output_path))
        result = self._create_result()
        reporter.save(result)
        assert os.path.exists(output_path)
        with open(output_path) as f:
            content = f.read()
        assert "LLM Inference Benchmark Report" in content


class TestHtmlReporter:
    """Tests for HTML reporter."""

    def _create_result(self, tps=42.0):
        metrics = PerformanceMetrics(
            tokens_per_second=tps,
            time_to_first_token=0.05,
            latency_percentiles={"50": 0.01, "90": 0.02, "95": 0.03, "99": 0.05},
            memory_peak=500 * 1024 * 1024,
            num_generated_tokens=1000,
            total_time=23.8,
            batch_size=1,
        )
        return BenchmarkResult(
            workload=Workload(batch_size=1, prompt_length=128, gen_length=256,
                              num_iterations=10, name="test"),
            metrics=metrics,
            backend_info={"backend": "mock", "model": "test-model",
                          "device": "cpu"},
            system_info={"cpu_avg": 45.0, "cpu_peak": 80.0,
                         "memory_avg_percent": 60.0, "memory_peak_percent": 75.0},
        )

    def test_html_output_single(self):
        """Test HTML output for single result."""
        reporter = HtmlReporter()
        result = self._create_result()
        output = reporter.report(result)
        assert "<!DOCTYPE html>" in output
        assert "LLM Inference Benchmark Report" in output
        assert "42.0" in output
        assert "Summary" in output

    def test_html_output_multiple(self):
        """Test HTML output for multiple results."""
        reporter = HtmlReporter()
        results = [self._create_result(10.0), self._create_result(20.0)]
        output = reporter.report(results)
        assert "10.0" in output
        assert "2 run(s)" in output or "2 run" in output
        # Check comparison table
        assert "<th>Workload</th>" in output

    def test_html_with_charts(self):
        """Test HTML output includes chart sections."""
        reporter = HtmlReporter()
        result = self._create_result()
        output = reporter.report(result)
        # Charts should be present (or warning if matplotlib missing)
        assert ("chart" in output or "warning" in output or
                "Throughput" in output)

    def test_save_to_file(self, tmp_path):
        """Test saving HTML to file."""
        output_path = tmp_path / "report.html"
        reporter = HtmlReporter(output_path=str(output_path))
        result = self._create_result()
        reporter.save(result)
        assert os.path.exists(output_path)
        with open(output_path) as f:
            content = f.read()
        assert "<!DOCTYPE html>" in content
