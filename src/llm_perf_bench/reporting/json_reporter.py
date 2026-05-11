"""JSON reporter for benchmark results."""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional, Union

from llm_perf_bench.benchmark import BenchmarkResult
from llm_perf_bench.reporting.base import BaseReporter

logger = logging.getLogger(__name__)


class JsonReporter(BaseReporter):
    """Produces structured JSON reports from benchmark results.

    Output includes all metrics, workload details, backend info, and
    system information in a machine-parseable format.
    """

    def __init__(
        self,
        output_path: Optional[str] = None,
        indent: int = 2,
        include_raw_latencies: bool = False,
    ) -> None:
        """Initialize the JSON reporter.

        Args:
            output_path: Optional file path to write JSON output.
            indent: JSON indentation level (default: 2).
            include_raw_latencies: Whether to include all raw latency values
                                   (can make output very large).
        """
        super().__init__(output_path)
        self.indent = indent
        self.include_raw_latencies = include_raw_latencies

    def report(self, result: Union[BenchmarkResult, List[BenchmarkResult]]) -> str:
        """Generate a JSON report from benchmark result(s).

        Args:
            result: Single result or list of results.

        Returns:
            JSON string representation.
        """
        results = self._ensure_list(result)
        data = self._build_report_data(results)
        return json.dumps(data, indent=self.indent, default=str)

    def _build_report_data(
        self, results: List[BenchmarkResult]
    ) -> Dict[str, Any]:
        """Build the report data structure.

        Args:
            results: List of benchmark results.

        Returns:
            Dict suitable for JSON serialization.
        """
        data: Dict[str, Any] = {
            "llm_perf_bench_version": "0.1.0",
            "num_results": len(results),
            "results": [],
        }

        for r in results:
            result_dict = r.to_dict()
            if not self.include_raw_latencies:
                # Remove raw latencies from metrics dict
                result_dict["metrics"].pop("latencies", None)
            data["results"].append(result_dict)

        # Add summary statistics if multiple results
        if len(results) > 1:
            tokens_per_secs = [r.metrics.tokens_per_second for r in results]
            data["summary"] = {
                "tokens_per_second_mean": (
                    sum(tokens_per_secs) / len(tokens_per_secs)
                    if tokens_per_secs
                    else 0.0
                ),
                "tokens_per_second_max": max(tokens_per_secs) if tokens_per_secs else 0.0,
                "tokens_per_second_min": min(tokens_per_secs) if tokens_per_secs else 0.0,
            }

        return data
