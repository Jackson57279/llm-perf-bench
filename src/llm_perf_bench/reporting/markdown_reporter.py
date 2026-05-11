"""Markdown reporter for benchmark results."""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Dict, List, Optional, Union

from llm_perf_bench.benchmark import BenchmarkResult
from llm_perf_bench.reporting.base import BaseReporter

logger = logging.getLogger(__name__)


class MarkdownReporter(BaseReporter):
    """Produces nicely formatted Markdown reports from benchmark results.

    Output includes summary tables, latency distributions, and system
    information suitable for inclusion in documentation or PR comments.
    """

    def __init__(self, output_path: Optional[str] = None) -> None:
        """Initialize the Markdown reporter.

        Args:
            output_path: Optional file path to write the report.
        """
        super().__init__(output_path)

    def report(self, result: Union[BenchmarkResult, List[BenchmarkResult]]) -> str:
        """Generate a Markdown report from benchmark result(s).

        Args:
            result: Single result or list of results.

        Returns:
            Markdown formatted string.
        """
        results = self._ensure_list(result)

        lines: List[str] = []
        lines.append("# LLM Inference Benchmark Report")
        lines.append("")
        lines.append(
            f"*Generated: {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S UTC')}*"
        )
        lines.append("")

        if len(results) == 1:
            lines.extend(self._format_single_result(results[0]))
        else:
            lines.extend(self._format_comparison(results))

        return "\n".join(lines)

    def _format_single_result(self, result: BenchmarkResult) -> List[str]:
        """Format a single benchmark result."""
        lines: List[str] = []

        # Overview table
        lines.append("## Benchmark Overview")
        lines.append("")
        lines.append("| Parameter | Value |")
        lines.append("|-----------|-------|")
        lines.append(
            f"| Model | `{result.backend_info.get('model', 'N/A')}` |"
        )
        lines.append(
            f"| Backend | `{result.backend_info.get('backend', 'N/A')}` |"
        )
        lines.append(
            f"| Device | `{result.backend_info.get('device', 'N/A')}` |"
        )
        lines.append(f"| Batch Size | {result.workload.batch_size} |")
        lines.append(f"| Prompt Length | {result.workload.prompt_length} |")
        lines.append(f"| Generation Length | {result.workload.gen_length} |")
        lines.append(f"| Iterations | {result.workload.num_iterations} |")
        lines.append("")

        # Performance metrics
        lines.append("## Performance Metrics")
        lines.append("")
        lines.append("| Metric | Value |")
        lines.append("|--------|-------|")
        lines.append(
            "| Tokens/sec | "
            f"{result.metrics.tokens_per_second:.2f} |"
        )
        lines.append(
            "| Time to First Token (ms) | "
            f"{result.metrics.time_to_first_token * 1000:.2f} |"
        )
        lines.append(
            "| Total Time (s) | "
            f"{result.metrics.total_time:.2f} |"
        )
        lines.append(
            "| Generated Tokens | "
            f"{result.metrics.num_generated_tokens} |"
        )
        lines.append(
            "| Peak Memory (MB) | "
            f"{result.metrics.memory_peak / (1024 * 1024):.1f} |"
        )
        lines.append("")

        # Latency percentiles
        if result.metrics.latency_percentiles:
            lines.append("### Latency Percentiles")
            lines.append("")
            lines.append("| Percentile | Latency (ms) |")
            lines.append("|------------|--------------|")
            for p, v in sorted(result.metrics.latency_percentiles.items()):
                lines.append(f"| P{p} | {v * 1000:.2f} |")
            lines.append("")

        # System info
        if result.system_info:
            lines.append("## System Resources")
            lines.append("")
            lines.append("| Metric | Value |")
            lines.append("|--------|-------|")
            lines.append(
                "| Avg CPU (%) | "
                f"{result.system_info.get('cpu_avg', 0):.1f} |"
            )
            lines.append(
                "| Peak CPU (%) | "
                f"{result.system_info.get('cpu_peak', 0):.1f} |"
            )
            lines.append(
                "| Avg Memory (%) | "
                f"{result.system_info.get('memory_avg_percent', 0):.1f} |"
            )
            lines.append(
                "| Peak Memory (%) | "
                f"{result.system_info.get('memory_peak_percent', 0):.1f} |"
            )
            lines.append("")

        return lines

    def _format_comparison(self, results: List[BenchmarkResult]) -> List[str]:
        """Format multiple results as a comparison table."""
        lines: List[str] = []

        lines.append("## Results Comparison")
        lines.append("")

        # Build comparison table
        lines.append("| Workload | Tokens/s | TTFT (ms) | P50 (ms) | P95 (ms) | P99 (ms) | Memory (MB) |")
        lines.append("|----------|----------|-----------|----------|----------|----------|-------------|")

        for r in results:
            w = r.workload
            name = w.name or f"BS{w.batch_size}/P{w.prompt_length}/G{w.gen_length}"
            lines.append(
                f"| {name} "
                f"| {r.metrics.tokens_per_second:.2f} "
                f"| {r.metrics.time_to_first_token * 1000:.2f} "
                f"| {r.metrics.latency_percentiles.get('50', 0) * 1000:.2f} "
                f"| {r.metrics.latency_percentiles.get('95', 0) * 1000:.2f} "
                f"| {r.metrics.latency_percentiles.get('99', 0) * 1000:.2f} "
                f"| {r.metrics.memory_peak / (1024 * 1024):.1f} |"
            )

        lines.append("")

        # Individual sections
        for i, r in enumerate(results):
            lines.append(f"### Run {i + 1}: {r.workload.name or r.workload}")
            lines.append("")
            detail_lines = self._format_single_result(r)
            # Skip the header and overview, just add content
            lines.extend(detail_lines[7:])  # Skip past title and overview table

        return lines
