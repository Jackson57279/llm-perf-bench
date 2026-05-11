"""Abstract base class for benchmark result reporters."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Union

from llm_perf_bench.benchmark import BenchmarkResult

logger = logging.getLogger(__name__)


class BaseReporter(ABC):
    """Abstract base class for all result reporters.

    Implementations should produce output in a specific format (JSON,
    Markdown, HTML, etc.) from a BenchmarkResult or list of results.
    """

    def __init__(self, output_path: Optional[str] = None) -> None:
        """Initialize the reporter.

        Args:
            output_path: Optional file path to write the report to.
                         If not provided, report is returned as a string.
        """
        self.output_path = output_path

    @abstractmethod
    def report(self, result: Union[BenchmarkResult, List[BenchmarkResult]]) -> str:
        """Generate a report from benchmark result(s).

        Args:
            result: Single result or list of results.

        Returns:
            Report as a string.
        """
        ...

    def save(self, result: Union[BenchmarkResult, List[BenchmarkResult]]) -> str:
        """Generate and optionally save a report to file.

        Args:
            result: Single result or list of results.

        Returns:
            The report string.
        """
        report_str = self.report(result)
        if self.output_path:
            try:
                with open(self.output_path, "w", encoding="utf-8") as f:
                    f.write(report_str)
                logger.info(f"Report saved to {self.output_path}")
            except OSError as e:
                logger.error(f"Failed to write report to {self.output_path}: {e}")
        return report_str

    def _ensure_list(
        self, result: Union[BenchmarkResult, List[BenchmarkResult]]
    ) -> List[BenchmarkResult]:
        """Convert single result to list if needed."""
        if isinstance(result, BenchmarkResult):
            return [result]
        return result
