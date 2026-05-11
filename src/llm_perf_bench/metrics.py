"""Performance metrics collection and analysis for LLM inference."""

from __future__ import annotations

import logging
import statistics
import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class PerformanceMetrics:
    """Container for all performance metrics from a benchmark run.

    Attributes:
        tokens_per_second: Average tokens generated per second.
        time_to_first_token: Latency until first token is generated (seconds).
        latency_percentiles: Dict of percentile -> latency in seconds.
        memory_peak: Peak memory usage during inference (bytes).
        memory_current: Current/final memory usage (bytes).
        num_prompt_tokens: Number of tokens in the prompt.
        num_generated_tokens: Number of tokens generated.
        batch_size: Batch size used during inference.
        total_time: Total inference time (seconds).
        latencies: Raw per-step latencies (seconds).
    """

    tokens_per_second: float = 0.0
    time_to_first_token: float = 0.0
    latency_percentiles: dict[str, float] = field(default_factory=dict)
    memory_peak: float = 0.0
    memory_current: float = 0.0
    num_prompt_tokens: int = 0
    num_generated_tokens: int = 0
    batch_size: int = 1
    total_time: float = 0.0
    latencies: List[float] = field(default_factory=list)

    def to_dict(self) -> dict:
        """Convert metrics to a serializable dictionary."""
        return {
            "tokens_per_second": self.tokens_per_second,
            "time_to_first_token": self.time_to_first_token,
            "latency_percentiles": self.latency_percentiles,
            "memory_peak_mb": self.memory_peak / (1024 * 1024),
            "memory_current_mb": self.memory_current / (1024 * 1024),
            "num_prompt_tokens": self.num_prompt_tokens,
            "num_generated_tokens": self.num_generated_tokens,
            "batch_size": self.batch_size,
            "total_time_seconds": self.total_time,
            "latency_mean": float(np.mean(self.latencies)) if self.latencies else 0.0,
            "latency_std": float(np.std(self.latencies)) if self.latencies else 0.0,
            "latency_min": float(np.min(self.latencies)) if self.latencies else 0.0,
            "latency_max": float(np.max(self.latencies)) if self.latencies else 0.0,
        }

    @classmethod
    def from_dict(cls, data: dict) -> PerformanceMetrics:
        """Create metrics from a dictionary."""
        return cls(
            tokens_per_second=data.get("tokens_per_second", 0.0),
            time_to_first_token=data.get("time_to_first_token", 0.0),
            latency_percentiles=data.get("latency_percentiles", {}),
            memory_peak=data.get("memory_peak_mb", 0.0) * (1024 * 1024),
            memory_current=data.get("memory_current_mb", 0.0) * (1024 * 1024),
            num_prompt_tokens=data.get("num_prompt_tokens", 0),
            num_generated_tokens=data.get("num_generated_tokens", 0),
            batch_size=data.get("batch_size", 1),
            total_time=data.get("total_time_seconds", 0.0),
            latencies=data.get("latencies", []),
        )

    def __str__(self) -> str:
        """Human-readable summary."""
        lines = [
            "PerformanceMetrics:",
            f"  Tokens/sec:       {self.tokens_per_second:.2f}",
            f"  TTFT (ms):        {self.time_to_first_token * 1000:.2f}",
            f"  Total time (s):   {self.total_time:.2f}",
            f"  Generated tokens: {self.num_generated_tokens}",
            f"  Memory peak (MB): {self.memory_peak / (1024 * 1024):.1f}",
        ]
        if self.latency_percentiles:
            lines.append("  Latency percentiles (ms):")
            for p, v in sorted(self.latency_percentiles.items()):
                lines.append(f"    P{p}: {v * 1000:.2f}")
        return "\n".join(lines)


class MetricsCollector:
    """Collects performance metrics during LLM inference.

    Usage:
        collector = MetricsCollector()
        collector.record_start()
        # ... run inference ...
        collector.record_step_latency(latency)
        collector.record_end(num_tokens=100)
        metrics = collector.compute()
    """

    def __init__(self) -> None:
        self._start_time: Optional[float] = None
        self._first_token_time: Optional[float] = None
        self._end_time: Optional[float] = None
        self._step_latencies: List[float] = []
        self._num_prompt_tokens: int = 0
        self._num_generated_tokens: int = 0
        self._batch_size: int = 1
        self._memory_peak: float = 0.0
        self._memory_current: float = 0.0

    def record_start(self, prompt_tokens: int = 0, batch_size: int = 1) -> None:
        """Record the start of inference.

        Resets per-iteration timing state (first_token_time, step latencies).

        Args:
            prompt_tokens: Number of tokens in the prompt.
            batch_size: Batch size being used.
        """
        self._start_time = time.monotonic()
        self._first_token_time = None  # Reset for new iteration
        self._step_latencies = []  # Reset for new iteration
        self._num_prompt_tokens = prompt_tokens
        self._batch_size = batch_size
        logger.debug(f"Benchmark started at {self._start_time}")

    def record_first_token(self) -> None:
        """Record the time the first token was generated."""
        if self._first_token_time is None:
            self._first_token_time = time.monotonic()
            logger.debug(f"First token at {self._first_token_time}")

    def record_step_latency(self, latency: float) -> None:
        """Record the latency of a single generation step.

        Args:
            latency: Time for one generation step in seconds.
        """
        self._step_latencies.append(latency)

    def record_end(self, generated_tokens: int) -> None:
        """Record the end of inference.

        Args:
            generated_tokens: Number of tokens generated.
        """
        self._end_time = time.monotonic()
        self._num_generated_tokens = generated_tokens
        logger.debug(f"Benchmark ended at {self._end_time}")

    def set_memory_usage(self, peak: float, current: float) -> None:
        """Set memory usage measurements.

        Args:
            peak: Peak memory usage in bytes.
            current: Current memory usage in bytes.
        """
        self._memory_peak = peak
        self._memory_current = current

    def compute(self) -> PerformanceMetrics:
        """Compute final performance metrics from collected data.

        Returns:
            A PerformanceMetrics instance with all computed values.
        """
        if self._start_time is None:
            raise RuntimeError("Must call record_start() before compute()")

        if self._end_time is None:
            self._end_time = time.monotonic()

        total_time = self._end_time - self._start_time
        time_to_first_token = 0.0
        if self._first_token_time is not None:
            time_to_first_token = self._first_token_time - self._start_time

        # Remove warmup from step latencies (first 20% or at least 1)
        warmup_count = max(1, len(self._step_latencies) // 5)
        gen_latencies = self._step_latencies[warmup_count:]

        tokens_per_second = 0.0
        if total_time > 0 and self._num_generated_tokens > 0:
            tokens_per_second = self._num_generated_tokens / total_time

        # Compute percentiles
        percentiles: dict[str, float] = {}
        if gen_latencies:
            latencies_np = np.array(gen_latencies)
            for p in [50, 90, 95, 99]:
                percentiles[str(p)] = float(np.percentile(latencies_np, p))

        return PerformanceMetrics(
            tokens_per_second=tokens_per_second,
            time_to_first_token=time_to_first_token,
            latency_percentiles=percentiles,
            memory_peak=self._memory_peak,
            memory_current=self._memory_current,
            num_prompt_tokens=self._num_prompt_tokens,
            num_generated_tokens=self._num_generated_tokens,
            batch_size=self._batch_size,
            total_time=total_time,
            latencies=gen_latencies,
        )

    @staticmethod
    def detect_outliers(latencies: List[float], factor: float = 1.5) -> List[int]:
        """Detect outlier latency values using IQR method.

        Args:
            latencies: List of latency values in seconds.
            factor: IQR multiplier for outlier threshold (default: 1.5).

        Returns:
            List of indices that are outliers.
        """
        if len(latencies) < 4:
            return []

        arr = np.array(latencies)
        q1 = float(np.percentile(arr, 25))
        q3 = float(np.percentile(arr, 75))
        iqr = q3 - q1
        lower = q1 - factor * iqr
        upper = q3 + factor * iqr
        outlier_indices = np.where((arr < lower) | (arr > upper))[0].tolist()
        logger.info(f"Detected {len(outlier_indices)} outliers (factor={factor})")
        return outlier_indices
