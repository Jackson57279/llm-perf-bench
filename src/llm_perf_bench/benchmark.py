"""Core benchmark runner for LLM inference performance measurement."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Type

import numpy as np

from llm_perf_bench.backends.base import BackendConfig, BaseBackend
from llm_perf_bench.metrics import MetricsCollector, PerformanceMetrics
from llm_perf_bench.monitoring.progress import ProgressTracker
from llm_perf_bench.monitoring.system_monitor import SystemMonitor
from llm_perf_bench.profiling import MemoryProfiler, SystemProfiler
from llm_perf_bench.workloads import Workload

logger = logging.getLogger(__name__)


@dataclass
class BenchmarkResult:
    """Result of a single benchmark run.

    Attributes:
        workload: The workload configuration used.
        metrics: Performance metrics collected.
        backend_info: Information about the backend used.
        system_info: System resource metrics during the run.
        timestamp: When the benchmark was run.
        metadata: Arbitrary metadata (git hash, environment, etc.).
    """

    workload: Workload
    metrics: PerformanceMetrics
    backend_info: Dict[str, Any]
    system_info: Dict[str, Any] = field(default_factory=dict)
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize result to a dictionary."""
        return {
            "workload": self.workload.to_dict(),
            "metrics": self.metrics.to_dict(),
            "backend_info": self.backend_info,
            "system_info": self.system_info,
            "timestamp": self.timestamp,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> BenchmarkResult:
        """Deserialize from a dictionary."""
        return cls(
            workload=Workload.from_dict(data.get("workload", {})),
            metrics=PerformanceMetrics.from_dict(data.get("metrics", {})),
            backend_info=data.get("backend_info", {}),
            system_info=data.get("system_info", {}),
            timestamp=data.get("timestamp", ""),
            metadata=data.get("metadata", {}),
        )

    def __str__(self) -> str:
        return (
            f"BenchmarkResult: {self.workload}\n"
            f"  Tokens/s: {self.metrics.tokens_per_second:.2f}\n"
            f"  TTFT: {self.metrics.time_to_first_token*1000:.1f}ms\n"
            f"  P50: {self.metrics.latency_percentiles.get('50', 0)*1000:.1f}ms"
        )


# Default prompt template for benchmarking
DEFAULT_PROMPT_TEMPLATE = (
    "The theory of relativity describes how {subject} "
    "and has been confirmed by numerous experiments. "
    "In particular, the equivalence principle states that "
    "inertial mass and gravitational mass are equivalent."
)


def _build_prompt(prompt_length: int) -> str:
    """Build a prompt of approximately the desired token length.

    Args:
        prompt_length: Target number of tokens (~4 chars per token).

    Returns:
        A string of roughly the right length.
    """
    base_prompt = DEFAULT_PROMPT_TEMPLATE.format(subject="gravity")
    target_chars = prompt_length * 4
    if len(base_prompt) >= target_chars:
        return base_prompt[:target_chars]

    repeats = (target_chars // len(base_prompt)) + 1
    repeated = (base_prompt + " ") * repeats
    return repeated[:target_chars]


class BenchmarkRunner:
    """Runs LLM inference benchmarks with specified backends and workloads.

    Handles model loading, warmup, inference iterations, metrics collection,
    and system monitoring.
    """

    def __init__(
        self,
        backend: BaseBackend,
        workload: Workload,
        num_warmup: int = 2,
        prompt_template: str = DEFAULT_PROMPT_TEMPLATE,
    ) -> None:
        """Initialize the benchmark runner.

        Args:
            backend: An initialized backend instance.
            workload: Workload configuration.
            num_warmup: Number of warmup iterations before measurement.
            prompt_template: Template for generating prompt text.
        """
        self.backend = backend
        self.workload = workload
        self.num_warmup = num_warmup
        self.prompt_template = prompt_template
        self._metrics_collector = MetricsCollector()
        self._memory_profiler = MemoryProfiler()
        self._system_profiler = SystemProfiler()
        self._system_monitor = SystemMonitor()
        self._progress = ProgressTracker()

    def run(self) -> BenchmarkResult:
        """Execute the full benchmark.

        Steps:
        1. Load model (if not already loaded)
        2. Warmup iterations
        3. Measured iterations with metrics collection
        4. System monitoring during run
        5. Compute and return results

        Returns:
            A BenchmarkResult with all collected metrics.

        Raises:
            RuntimeError: If inference fails during benchmark.
        """
        logger.info(
            f"Starting benchmark: {self.workload}"
        )

        # Load model if needed
        if not self.backend.is_loaded:
            logger.info("Loading model...")
            self.backend.load_model()

        # Build prompt
        prompt = _build_prompt(self.workload.prompt_length)
        logger.debug(f"Prompt length: {len(prompt)} chars")

        # Start system monitoring
        self._system_monitor.start()
        self._memory_profiler.snapshot()

        # Warmup
        if self.num_warmup > 0:
            logger.info(f"Running {self.num_warmup} warmup iterations...")
            for i in range(self.num_warmup):
                self.backend.generate(
                    prompt=prompt,
                    max_new_tokens=self.workload.gen_length,
                )
                logger.debug(f"Warmup iteration {i+1}/{self.num_warmup} complete")

        # Measured iterations
        logger.info(
            f"Running {self.workload.num_iterations} measured iterations..."
        )

        all_metrics: List[PerformanceMetrics] = []
        self._progress.start(
            total=self.workload.num_iterations,
            desc="Benchmarking",
        )

        try:
            for iteration in range(self.workload.num_iterations):
                self._progress.update(iteration)

                # Record start
                self._metrics_collector.record_start(
                    prompt_tokens=self.workload.prompt_length,
                    batch_size=self.workload.batch_size,
                )

                # Run inference
                gen_result = self.backend.generate(
                    prompt=prompt,
                    max_new_tokens=self.workload.gen_length,
                )

                # Record metrics
                latencies = gen_result.get("latencies", [])
                for lat in latencies:
                    self._metrics_collector.record_step_latency(lat)

                if gen_result.get("time_to_first_token"):
                    self._metrics_collector.record_first_token()

                self._metrics_collector.record_end(
                    generated_tokens=gen_result.get("num_output_tokens", 0)
                )

                # Memory snapshot
                self._memory_profiler.snapshot()

                # Set memory in collector
                self._metrics_collector.set_memory_usage(
                    peak=self._memory_profiler.peak_rss,
                    current=self._memory_profiler.current_rss,
                )

                # Compute iteration metrics
                iteration_metrics = self._metrics_collector.compute()
                all_metrics.append(iteration_metrics)

        except Exception as e:
            logger.error(f"Benchmark failed at iteration {iteration}: {e}")
            raise RuntimeError(f"Benchmark failed: {e}") from e

        finally:
            self._progress.finish()
            self._system_monitor.stop()

        # Aggregate metrics across iterations
        aggregated = self._aggregate_metrics(all_metrics)

        # Collect system info
        system_snapshots = self._system_monitor.get_snapshots()
        system_info = {
            "cpu_avg": (
                sum(s.cpu_percent for s in system_snapshots) / len(system_snapshots)
                if system_snapshots
                else 0.0
            ),
            "cpu_peak": (
                max(s.cpu_percent for s in system_snapshots)
                if system_snapshots
                else 0.0
            ),
            "memory_avg_percent": (
                sum(s.memory_percent for s in system_snapshots) / len(system_snapshots)
                if system_snapshots
                else 0.0
            ),
            "memory_peak_percent": (
                max(s.memory_percent for s in system_snapshots)
                if system_snapshots
                else 0.0
            ),
            "num_snapshots": len(system_snapshots),
        }

        result = BenchmarkResult(
            workload=self.workload,
            metrics=aggregated,
            backend_info=self.backend.get_info(),
            system_info=system_info,
        )

        logger.info(f"Benchmark complete: {result.metrics.tokens_per_second:.2f} tokens/s")
        return result

    def _aggregate_metrics(
        self, metrics_list: List[PerformanceMetrics]
    ) -> PerformanceMetrics:
        """Aggregate multiple iterations' metrics into a single summary.

        Args:
            metrics_list: List of per-iteration metrics.

        Returns:
            A single PerformanceMetrics with averaged/aggregated values.
        """
        if not metrics_list:
            return PerformanceMetrics()

        # Average key metrics
        tokens_per_sec = np.mean([m.tokens_per_second for m in metrics_list])
        ttft = np.mean([m.time_to_first_token for m in metrics_list])
        total_time = sum(m.total_time for m in metrics_list)

        # Aggregate all latencies
        all_latencies: List[float] = []
        for m in metrics_list:
            all_latencies.extend(m.latencies)

        # Compute percentiles from all latencies
        percentiles: Dict[str, float] = {}
        if all_latencies:
            latencies_np = np.array(all_latencies)
            for p in [50, 90, 95, 99]:
                percentiles[str(p)] = float(np.percentile(latencies_np, p))

        total_tokens = sum(m.num_generated_tokens for m in metrics_list)

        return PerformanceMetrics(
            tokens_per_second=tokens_per_sec,
            time_to_first_token=float(ttft),
            latency_percentiles=percentiles,
            memory_peak=metrics_list[-1].memory_peak if metrics_list else 0,
            memory_current=metrics_list[-1].memory_current if metrics_list else 0,
            num_prompt_tokens=metrics_list[0].num_prompt_tokens if metrics_list else 0,
            num_generated_tokens=total_tokens,
            batch_size=metrics_list[0].batch_size if metrics_list else 1,
            total_time=total_time,
            latencies=all_latencies,
        )

    def cleanup(self) -> None:
        """Clean up resources and unload the model."""
        logger.info("Cleaning up benchmark resources...")
        self._system_monitor.stop()
        if self.backend.is_loaded:
            self.backend.unload_model()
        self._memory_profiler.clear()
        self._system_profiler.clear()
