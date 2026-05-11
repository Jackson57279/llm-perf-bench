"""System resource monitoring during benchmark execution."""

from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass
from typing import List, Optional

logger = logging.getLogger(__name__)

try:
    import psutil

    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False
    logger.debug("psutil not available; system monitoring disabled")


@dataclass
class MonitoredSystemMetrics:
    """System resource usage snapshot from the monitoring thread.

    Attributes:
        cpu_percent: CPU usage percentage.
        memory_percent: RAM usage percentage.
        memory_used_gb: RAM used in GB.
        memory_total_gb: Total RAM in GB.
        timestamp: Monotonic timestamp of the snapshot.
    """

    cpu_percent: float = 0.0
    memory_percent: float = 0.0
    memory_used_gb: float = 0.0
    memory_total_gb: float = 0.0
    timestamp: float = 0.0


class SystemMonitor:
    """Background thread that periodically samples system resource usage.

    Runs a lightweight monitoring loop during benchmark execution to
    capture CPU and memory utilization.
    """

    def __init__(self, interval: float = 0.5) -> None:
        """Initialize the system monitor.

        Args:
            interval: Sampling interval in seconds (default: 0.5).
        """
        self._interval = interval
        self._snapshots: List[MonitoredSystemMetrics] = []
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._process = None
        self._has_psutil = HAS_PSUTIL

        if self._has_psutil:
            try:
                self._process = psutil.Process(os.getpid())
            except (psutil.Error, Exception):
                self._process = None

    def start(self) -> None:
        """Start the monitoring thread."""
        if self._thread is not None and self._thread.is_alive():
            logger.debug("System monitor already running")
            return

        self._stop_event.clear()
        self._snapshots.clear()
        self._thread = threading.Thread(
            target=self._monitor_loop,
            name="system-monitor",
            daemon=True,
        )
        self._thread.start()
        logger.debug("System monitor started")

    def stop(self) -> None:
        """Stop the monitoring thread and collect final samples."""
        if self._thread is None:
            return

        self._stop_event.set()
        self._thread.join(timeout=2.0)
        self._thread = None
        logger.debug(f"System monitor stopped ({len(self._snapshots)} samples)")

    def get_snapshots(self) -> List[MonitoredSystemMetrics]:
        """Get all collected system metric snapshots.

        Returns:
            List of MonitoredSystemMetrics snapshots.
        """
        with self._lock:
            return list(self._snapshots)

    def _monitor_loop(self) -> None:
        """Main monitoring loop running in a background thread."""
        while not self._stop_event.is_set():
            try:
                snapshot = self._sample()
                with self._lock:
                    self._snapshots.append(snapshot)
            except Exception as e:
                logger.debug(f"System monitor sampling error: {e}")

            self._stop_event.wait(self._interval)

    def _sample(self) -> MonitoredSystemMetrics:
        """Sample current system metrics.

        Returns:
            A MonitoredSystemMetrics snapshot.
        """
        cpu = 0.0
        mem_percent = 0.0
        mem_used = 0.0
        mem_total = 0.0

        if self._has_psutil:
            try:
                cpu = psutil.cpu_percent(interval=0)
                mem = psutil.virtual_memory()
                mem_percent = mem.percent
                mem_used = mem.used / (1024**3)
                mem_total = mem.total / (1024**3)
            except (psutil.Error, AttributeError):
                pass

        return MonitoredSystemMetrics(
            cpu_percent=cpu,
            memory_percent=mem_percent,
            memory_used_gb=mem_used,
            memory_total_gb=mem_total,
            timestamp=time.monotonic(),
        )
