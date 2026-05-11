"""Compare multiple benchmark runs to detect speedups and regressions."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from llm_perf_bench.benchmark import BenchmarkResult

logger = logging.getLogger(__name__)


@dataclass
class ComparisonResult:
    """Result of comparing two or more benchmark runs.

    Attributes:
        baseline_name: Name/description of the baseline run.
        comparison_name: Name/description of the comparison run.
        speedups: Dict mapping metric names to speedup ratios (>1 means faster).
        regressions: Dict mapping metric names to regression ratios.
        details: Detailed comparison data.
    """

    baseline_name: str = "baseline"
    comparison_name: str = "comparison"
    speedups: Dict[str, float] = field(default_factory=dict)
    regressions: Dict[str, float] = field(default_factory=dict)
    details: Dict[str, dict] = field(default_factory=dict)

    def __str__(self) -> str:
        lines = [
            f"Comparison: {self.baseline_name} vs {self.comparison_name}",
            "--- Speedups ---",
        ]
        for metric, ratio in sorted(self.speedups.items()):
            lines.append(f"  {metric}: {ratio:.2f}x")
        if self.regressions:
            lines.append("--- Regressions ---")
            for metric, ratio in sorted(self.regressions.items()):
                lines.append(f"  {metric}: {ratio:.2f}x")
        return "\n".join(lines)


class RunComparer:
    """Compares multiple benchmark runs and computes speedups/regressions.

    Can compare two specific runs by index, or find the best/worst
    performing runs from a collection.
    """

    @staticmethod
    def compare(
        baseline: BenchmarkResult,
        comparison: BenchmarkResult,
        baseline_name: str = "baseline",
        comparison_name: str = "comparison",
    ) -> ComparisonResult:
        """Compare two benchmark runs for speedups and regressions.

        For throughput metrics (tokens_per_second), a ratio >1 means
        the comparison is faster. For latency metrics (TTFT, percentiles),
        a ratio >1 means the comparison is slower (higher latency).

        Args:
            baseline: The baseline benchmark result.
            comparison: The comparison result.
            baseline_name: Label for the baseline.
            comparison_name: Label for the comparison.

        Returns:
            A ComparisonResult with computed speedups and regressions.
        """
        speedups: Dict[str, float] = {}
        regressions: Dict[str, float] = {}
        details: Dict[str, dict] = {}

        # Throughput: higher is better
        b_tps = baseline.metrics.tokens_per_second
        c_tps = comparison.metrics.tokens_per_second
        if b_tps > 0:
            tps_ratio = c_tps / b_tps
            if tps_ratio >= 1.0:
                speedups["tokens_per_second"] = tps_ratio
            else:
                regressions["tokens_per_second"] = tps_ratio
            details["tokens_per_second"] = {
                "baseline": b_tps,
                "comparison": c_tps,
                "ratio": tps_ratio,
            }

        # TTFT: lower is better
        b_ttft = baseline.metrics.time_to_first_token
        c_ttft = comparison.metrics.time_to_first_token
        if b_ttft > 0:
            ttft_ratio = b_ttft / c_ttft if c_ttft > 0 else float("inf")
            if ttft_ratio >= 1.0:
                speedups["time_to_first_token"] = ttft_ratio
            else:
                regressions["time_to_first_token"] = ttft_ratio
            details["time_to_first_token"] = {
                "baseline_ms": b_ttft * 1000,
                "comparison_ms": c_ttft * 1000,
                "ratio": ttft_ratio,
            }

        # Latency percentiles: lower is better
        for p in ["50", "90", "95", "99"]:
            b_lat = baseline.metrics.latency_percentiles.get(p, 0)
            c_lat = comparison.metrics.latency_percentiles.get(p, 0)
            if b_lat > 0 and c_lat > 0:
                lat_ratio = b_lat / c_lat
                if lat_ratio >= 1.0:
                    speedups[f"p{p}_latency"] = lat_ratio
                else:
                    regressions[f"p{p}_latency"] = lat_ratio
                details[f"p{p}_latency"] = {
                    "baseline_ms": b_lat * 1000,
                    "comparison_ms": c_lat * 1000,
                    "ratio": lat_ratio,
                }

        return ComparisonResult(
            baseline_name=baseline_name,
            comparison_name=comparison_name,
            speedups=speedups,
            regressions=regressions,
            details=details,
        )

    @staticmethod
    def compare_all(
        results: List[BenchmarkResult],
        names: Optional[List[str]] = None,
    ) -> Dict[str, ComparisonResult]:
        """Compare all pairs of benchmark runs.

        Args:
            results: List of benchmark results.
            names: Optional list of names for each result.

        Returns:
            Dict mapping "name1 vs name2" to ComparisonResult.
        """
        if names is None:
            names = [f"Run {i + 1}" for i in range(len(results))]

        comparisons: Dict[str, ComparisonResult] = {}
        for i in range(len(results)):
            for j in range(i + 1, len(results)):
                key = f"{names[i]} vs {names[j]}"
                comparisons[key] = RunComparer.compare(
                    results[i],
                    results[j],
                    baseline_name=names[i],
                    comparison_name=names[j],
                )

        return comparisons

    @staticmethod
    def rank_by_throughput(
        results: List[BenchmarkResult],
        names: Optional[List[str]] = None,
    ) -> List[tuple]:
        """Rank benchmark runs by throughput (highest first).

        Args:
            results: List of benchmark results.
            names: Optional list of names for each result.

        Returns:
            List of (name, tokens_per_second) tuples sorted descending.
        """
        if names is None:
            names = [f"Run {i + 1}" for i in range(len(results))]

        ranked = [
            (names[i], r.metrics.tokens_per_second)
            for i, r in enumerate(results)
        ]
        ranked.sort(key=lambda x: x[1], reverse=True)
        return ranked

    @staticmethod
    def find_best_and_worst(
        results: List[BenchmarkResult],
        names: Optional[List[str]] = None,
        metric: str = "tokens_per_second",
    ) -> Dict[str, tuple]:
        """Find the best and worst performing runs for a given metric.

        Args:
            results: List of benchmark results.
            names: Optional list of names for each result.
            metric: Metric to rank by (default: tokens_per_second).

        Returns:
            Dict with 'best' and 'worst' keys mapping to (name, value).
        """
        if names is None:
            names = [f"Run {i + 1}" for i in range(len(results))]

        if metric == "tokens_per_second":
            values = [r.metrics.tokens_per_second for r in results]
            best_idx = int(np.argmax(values))
            worst_idx = int(np.argmin(values))
        elif metric == "time_to_first_token":
            values = [r.metrics.time_to_first_token for r in results]
            best_idx = int(np.argmin(values))  # lower is better
            worst_idx = int(np.argmax(values))
        elif metric in ("p50", "p90", "p95", "p99"):
            p = metric[1:]
            values = [
                r.metrics.latency_percentiles.get(p, 0) for r in results
            ]
            best_idx = int(np.argmin([v for v in values if v > 0] or [0]))
            worst_idx = int(np.argmax(values))
        else:
            raise ValueError(f"Unknown metric: {metric}")

        return {
            "best": (names[best_idx], values[best_idx]),
            "worst": (names[worst_idx], values[worst_idx]),
        }
