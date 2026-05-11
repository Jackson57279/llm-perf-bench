"""Statistical analysis tools for benchmark results."""

from __future__ import annotations

import logging
import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from llm_perf_bench.benchmark import BenchmarkResult
from llm_perf_bench.metrics import PerformanceMetrics

logger = logging.getLogger(__name__)


class StatisticsAnalyzer:
    """Computes summary statistics and confidence intervals for benchmark runs.

    Provides statistical methods for analyzing performance data including
    mean, median, standard deviation, confidence intervals, and
    distribution analysis.
    """

    @staticmethod
    def summary(result: BenchmarkResult) -> Dict[str, float]:
        """Compute a comprehensive statistical summary for a result.

        Args:
            result: A single benchmark result.

        Returns:
            Dict with keys: mean_tps, std_tps, median_latency, mean_latency,
            p90_latency, p95_latency, p99_latency, ci_lower, ci_upper, etc.
        """
        latencies = result.metrics.latencies
        if not latencies:
            return {
                "tokens_per_second": result.metrics.tokens_per_second,
                "total_time": result.metrics.total_time,
                "num_generated_tokens": result.metrics.num_generated_tokens,
            }

        arr = np.array(latencies)

        n = len(arr)
        mean_lat = float(np.mean(arr))
        std_lat = float(np.std(arr, ddof=1)) if n > 1 else 0.0
        sem = std_lat / math.sqrt(n) if n > 0 else 0.0

        # 95% confidence interval for mean latency
        ci_95 = 1.96 * sem  # Normal approximation

        summary_dict: Dict[str, float] = {
            "tokens_per_second": result.metrics.tokens_per_second,
            "time_to_first_token_ms": result.metrics.time_to_first_token * 1000,
            "total_time": result.metrics.total_time,
            "num_generated_tokens": result.metrics.num_generated_tokens,
            "num_latency_samples": n,
            "mean_latency_ms": mean_lat * 1000,
            "std_latency_ms": std_lat * 1000,
            "median_latency_ms": float(np.median(arr)) * 1000,
            "min_latency_ms": float(np.min(arr)) * 1000,
            "max_latency_ms": float(np.max(arr)) * 1000,
            "p90_latency_ms": float(np.percentile(arr, 90)) * 1000,
            "p95_latency_ms": float(np.percentile(arr, 95)) * 1000,
            "p99_latency_ms": float(np.percentile(arr, 99)) * 1000,
            "ci_mean_latency_lower_ms": (mean_lat - ci_95) * 1000,
            "ci_mean_latency_upper_ms": (mean_lat + ci_95) * 1000,
            "coefficient_of_variation": (
                std_lat / mean_lat if mean_lat > 0 else 0.0
            ),
        }

        return summary_dict

    @staticmethod
    def confidence_interval(
        values: List[float], confidence: float = 0.95
    ) -> Tuple[float, float]:
        """Compute confidence interval for a list of values.

        Args:
            values: List of measured values.
            confidence: Confidence level (default: 0.95).

        Returns:
            Tuple of (lower_bound, upper_bound).
        """
        if len(values) < 2:
            return (0.0, 0.0) if not values else (values[0], values[0])

        arr = np.array(values)
        n = len(arr)
        mean = float(np.mean(arr))
        std = float(np.std(arr, ddof=1))
        sem = std / math.sqrt(n)

        # z-score for common confidence levels
        z_scores = {0.90: 1.645, 0.95: 1.96, 0.99: 2.576}
        z = z_scores.get(confidence, 1.96)

        margin = z * sem
        return (mean - margin, mean + margin)

    @staticmethod
    def analyze_stability(result: BenchmarkResult) -> Dict[str, str]:
        """Analyze the stability of a benchmark run.

        Evaluates latency variance, outlier presence, and overall
        stability of the measurement.

        Args:
            result: A benchmark result.

        Returns:
            Dict with stability assessment.
        """
        latencies = result.metrics.latencies
        if not latencies:
            return {"stability": "unknown", "reason": "No latency data available"}

        arr = np.array(latencies)
        cv = float(np.std(arr)) / float(np.mean(arr)) if np.mean(arr) > 0 else 0.0

        # IQR-based outlier detection
        q1 = float(np.percentile(arr, 25))
        q3 = float(np.percentile(arr, 75))
        iqr = q3 - q1
        outliers = arr[(arr < q1 - 1.5 * iqr) | (arr > q3 + 1.5 * iqr)]
        outlier_pct = len(outliers) / len(arr) * 100

        if cv < 0.05 and outlier_pct < 1:
            stability = "excellent"
        elif cv < 0.10 and outlier_pct < 5:
            stability = "good"
        elif cv < 0.20 and outlier_pct < 10:
            stability = "fair"
        else:
            stability = "poor"

        return {
            "stability": stability,
            "coefficient_of_variation": f"{cv:.4f}",
            "outlier_percentage": f"{outlier_pct:.1f}%",
            "num_outliers": str(len(outliers)),
            "total_samples": str(len(latencies)),
        }

    @staticmethod
    def compare_metrics(
        results: List[BenchmarkResult],
    ) -> Dict[str, List[float]]:
        """Extract a comparable metric across multiple results.

        Args:
            results: List of benchmark results.

        Returns:
            Dict mapping metric names to lists of values.
        """
        return {
            "tokens_per_second": [r.metrics.tokens_per_second for r in results],
            "time_to_first_token_ms": [
                r.metrics.time_to_first_token * 1000 for r in results
            ],
            "p50_latency_ms": [
                r.metrics.latency_percentiles.get("50", 0) * 1000 for r in results
            ],
            "p95_latency_ms": [
                r.metrics.latency_percentiles.get("95", 0) * 1000 for r in results
            ],
            "total_time": [r.metrics.total_time for r in results],
            "memory_peak_mb": [
                r.metrics.memory_peak / (1024 * 1024) for r in results
            ],
        }
