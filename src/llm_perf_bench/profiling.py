"""Memory, latency, and system profiling utilities for LLM benchmarks."""

from __future__ import annotations

import logging
import os
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from threading import Lock
from typing import Dict, Iterator, List, Optional

import numpy as np

logger = logging.getLogger(__name__)

try:
    import psutil

    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False
    logger.warning("psutil not available; system profiling will be limited")


@dataclass
class MemorySnapshot:
    """A snapshot of memory usage at a point in time."""

    timestamp: float
    rss_bytes: int = 0
    vms_bytes: int = 0
    torch_allocated_bytes: int = 0
    torch_reserved_bytes: int = 0


@dataclass
class LatencyRecord:
    """A record of an operation's latency."""

    operation: str
    start_time: float
    end_time: float
    duration: float


class MemoryProfiler:
    """Tracks memory usage over time during benchmark execution.

    Supports both system-level (via psutil) and PyTorch-level memory tracking.
    """

    def __init__(self) -> None:
        self._snapshots: List[MemorySnapshot] = []
        self._lock = Lock()
        self._process = None
        if HAS_PSUTIL:
            try:
                self._process = psutil.Process(os.getpid())
            except (psutil.Error, Exception) as e:
                logger.warning(f"Failed to get process info: {e}")

    def snapshot(self) -> MemorySnapshot:
        """Take a memory usage snapshot.

        Returns:
            A MemorySnapshot with current memory usage.
        """
        rss = 0
        vms = 0
        if self._process is not None:
            try:
                mem_info = self._process.memory_info()
                rss = mem_info.rss
                vms = mem_info.vms
            except (psutil.Error, AttributeError):
                pass

        torch_allocated = 0
        torch_reserved = 0
        try:
            import torch

            if torch.cuda.is_available():
                torch_allocated = torch.cuda.memory_allocated()
                torch_reserved = torch.cuda.memory_reserved()
            else:
                torch_allocated = 0
                torch_reserved = 0
        except (ImportError, RuntimeError):
            pass

        snap = MemorySnapshot(
            timestamp=time.monotonic(),
            rss_bytes=rss,
            vms_bytes=vms,
            torch_allocated_bytes=torch_allocated,
            torch_reserved_bytes=torch_reserved,
        )

        with self._lock:
            self._snapshots.append(snap)

        return snap

    @property
    def peak_rss(self) -> int:
        """Peak RSS memory usage across all snapshots (bytes)."""
        with self._lock:
            if not self._snapshots:
                return 0
            return max(s.rss_bytes for s in self._snapshots)

    @property
    def peak_torch_allocated(self) -> int:
        """Peak PyTorch allocated memory (bytes)."""
        with self._lock:
            if not self._snapshots:
                return 0
            return max(s.torch_allocated_bytes for s in self._snapshots)

    @property
    def current_rss(self) -> int:
        """Most recent RSS memory usage (bytes)."""
        with self._lock:
            if not self._snapshots:
                return 0
            return self._snapshots[-1].rss_bytes

    @property
    def current_torch_allocated(self) -> int:
        """Most recent PyTorch allocated memory (bytes)."""
        with self._lock:
            if not self._snapshots:
                return 0
            return self._snapshots[-1].torch_allocated_bytes

    def clear(self) -> None:
        """Clear all recorded snapshots."""
        with self._lock:
            self._snapshots.clear()

    def __len__(self) -> int:
        return len(self._snapshots)


class LatencyProfiler:
    """Measures and records operation latencies.

    Supports wall-clock timing for arbitrary code blocks.
    """

    def __init__(self) -> None:
        self._records: List[LatencyRecord] = []
        self._lock = Lock()

    @contextmanager
    def measure(self, operation: str) -> Iterator[None]:
        """Context manager to measure the duration of a code block.

        Args:
            operation: Name/label for the operation being measured.

        Yields:
            None; wraps the code block to time.
        """
        start = time.monotonic()
        try:
            yield
        finally:
            end = time.monotonic()
            duration = end - start
            record = LatencyRecord(
                operation=operation,
                start_time=start,
                end_time=end,
                duration=duration,
            )
            with self._lock:
                self._records.append(record)
            logger.debug(f"{operation}: {duration*1000:.2f}ms")

    def record(self, operation: str, duration: float) -> None:
        """Manually record a latency measurement.

        Args:
            operation: Name/label for the operation.
            duration: Duration in seconds.
        """
        now = time.monotonic()
        record = LatencyRecord(
            operation=operation,
            start_time=now - duration,
            end_time=now,
            duration=duration,
        )
        with self._lock:
            self._records.append(record)

    def get_records(self, operation: Optional[str] = None) -> List[LatencyRecord]:
        """Get latency records, optionally filtered by operation name.

        Args:
            operation: If provided, only return records for this operation.

        Returns:
            List of matching LatencyRecord instances.
        """
        with self._lock:
            if operation is None:
                return list(self._records)
            return [r for r in self._records if r.operation == operation]

    def summary(self, operation: Optional[str] = None) -> dict:
        """Get summary statistics for recorded latencies.

        Args:
            operation: Optional filter by operation name.

        Returns:
            Dict with keys: count, mean, std, min, max, p50, p90, p95, p99.
        """
        records = self.get_records(operation)
        if not records:
            return {
                "count": 0,
                "mean": 0.0,
                "std": 0.0,
                "min": 0.0,
                "max": 0.0,
                "p50": 0.0,
                "p90": 0.0,
                "p95": 0.0,
                "p99": 0.0,
            }

        durations = np.array([r.duration for r in records])
        return {
            "count": len(durations),
            "mean": float(np.mean(durations)),
            "std": float(np.std(durations)),
            "min": float(np.min(durations)),
            "max": float(np.max(durations)),
            "p50": float(np.percentile(durations, 50)),
            "p90": float(np.percentile(durations, 90)),
            "p95": float(np.percentile(durations, 95)),
            "p99": float(np.percentile(durations, 99)),
        }

    def clear(self) -> None:
        """Clear all recorded latency records."""
        with self._lock:
            self._records.clear()


@dataclass
class SystemMetrics:
    """System resource usage snapshot."""

    cpu_percent: float = 0.0
    memory_percent: float = 0.0
    memory_used_gb: float = 0.0
    memory_total_gb: float = 0.0
    swap_percent: float = 0.0
    disk_io_read_mb: float = 0.0
    disk_io_write_mb: float = 0.0
    timestamp: float = 0.0


class SystemProfiler:
    """Profiles system-level resources (CPU, RAM, swap, disk I/O)."""

    def __init__(self) -> None:
        self._snapshots: List[SystemMetrics] = []
        self._lock = Lock()
        self._initial_io: Optional[tuple] = None
        self._has_psutil = HAS_PSUTIL

        if self._has_psutil:
            try:
                self._initial_io = psutil.disk_io_counters()
            except (psutil.Error, AttributeError):
                self._initial_io = None

    def snapshot(self) -> SystemMetrics:
        """Take a system resource snapshot.

        Returns:
            SystemMetrics with current resource usage.
        """
        metrics = SystemMetrics(timestamp=time.monotonic())

        if self._has_psutil:
            try:
                metrics.cpu_percent = psutil.cpu_percent(interval=0.1)
                mem = psutil.virtual_memory()
                metrics.memory_percent = mem.percent
                metrics.memory_used_gb = mem.used / (1024**3)
                metrics.memory_total_gb = mem.total / (1024**3)
                swap = psutil.swap_memory()
                metrics.swap_percent = swap.percent

                current_io = psutil.disk_io_counters()
                if self._initial_io and current_io:
                    metrics.disk_io_read_mb = (
                        current_io.read_bytes - self._initial_io.read_bytes
                    ) / (1024 * 1024)
                    metrics.disk_io_write_mb = (
                        current_io.write_bytes - self._initial_io.write_bytes
                    ) / (1024 * 1024)
            except (psutil.Error, AttributeError) as e:
                logger.debug(f"Failed to get system metrics: {e}")

        with self._lock:
            self._snapshots.append(metrics)

        return metrics

    @property
    def peak_cpu(self) -> float:
        """Peak CPU usage across all snapshots (percent)."""
        with self._lock:
            if not self._snapshots:
                return 0.0
            return max(s.cpu_percent for s in self._snapshots)

    @property
    def peak_memory_percent(self) -> float:
        """Peak memory usage across all snapshots (percent)."""
        with self._lock:
            if not self._snapshots:
                return 0.0
            return max(s.memory_percent for s in self._snapshots)

    def average_cpu(self) -> float:
        """Average CPU usage across all snapshots."""
        with self._lock:
            if not self._snapshots:
                return 0.0
            return sum(s.cpu_percent for s in self._snapshots) / len(self._snapshots)

    def clear(self) -> None:
        """Clear all recorded snapshots."""
        with self._lock:
            self._snapshots.clear()

    @property
    def snapshots(self) -> List[SystemMetrics]:
        """Get all recorded snapshots."""
        with self._lock:
            return list(self._snapshots)
