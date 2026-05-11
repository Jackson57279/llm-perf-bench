"""Progress bars and status display for benchmark execution."""

from __future__ import annotations

import logging
from typing import Optional

from tqdm import tqdm

logger = logging.getLogger(__name__)


class ProgressTracker:
    """Tracks and displays benchmark progress using tqdm progress bars.

    Provides a simple interface for showing iteration progress,
    estimated time remaining, and descriptive status messages.
    """

    def __init__(self, use_tqdm: bool = True) -> None:
        """Initialize the progress tracker.

        Args:
            use_tqdm: Whether to show tqdm progress bars. Set to False
                     for non-interactive environments.
        """
        self._use_tqdm = use_tqdm
        self._progress_bar: Optional[tqdm] = None
        self._total: int = 0
        self._current: int = 0
        self._desc: str = ""

    def start(self, total: int, desc: str = "Benchmarking") -> None:
        """Start tracking progress.

        Args:
            total: Total number of iterations expected.
            desc: Description to show alongside the progress bar.
        """
        self._total = total
        self._current = 0
        self._desc = desc

        if self._use_tqdm:
            self._progress_bar = tqdm(
                total=total,
                desc=desc,
                unit="iter",
                unit_scale=False,
                bar_format=(
                    "{desc}: {percentage:3.0f}%|{bar}| "
                    "{n_fmt}/{total_fmt} [{elapsed}<{remaining}, "
                    "{rate_fmt}]"
                ),
            )
        else:
            logger.info(f"{desc}: 0/{total}")

    def update(self, current: Optional[int] = None) -> None:
        """Advance the progress by one step, or set to a specific value.

        Args:
            current: If provided, set the progress to this value.
                    Otherwise, increment by 1.
        """
        if self._progress_bar is not None:
            if current is not None:
                increment = current - self._current
                self._progress_bar.update(increment)
            else:
                self._progress_bar.update(1)

        self._current = current if current is not None else self._current + 1

        if not self._use_tqdm and self._total > 0:
            pct = (self._current / self._total) * 100
            if self._current % max(1, self._total // 10) == 0:
                logger.info(
                    f"{self._desc}: {self._current}/{self._total} ({pct:.0f}%)"
                )

    def finish(self) -> None:
        """Mark progress as complete and close the progress bar."""
        if self._progress_bar is not None:
            self._progress_bar.update(self._total - self._current)
            self._progress_bar.close()
            self._progress_bar = None

        if not self._use_tqdm:
            logger.info(f"{self._desc}: complete ({self._total}/{self._total})")

    def set_description(self, desc: str) -> None:
        """Update the description text shown with the progress bar.

        Args:
            desc: New description text.
        """
        self._desc = desc
        if self._progress_bar is not None:
            self._progress_bar.set_description(desc)

    @property
    def current(self) -> int:
        """Current progress count."""
        return self._current

    @property
    def total(self) -> int:
        """Total expected count."""
        return self._total

    @property
    def is_running(self) -> bool:
        """Whether progress tracking is currently active."""
        return self._progress_bar is not None
