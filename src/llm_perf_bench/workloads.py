"""Workload definitions and presets for LLM inference benchmarks."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class Workload:
    """Defines a single benchmark workload configuration.

    Attributes:
        batch_size: Number of sequences to process in parallel.
        prompt_length: Number of tokens in the input prompt.
        gen_length: Number of tokens to generate.
        num_iterations: Number of inference iterations to run.
        name: Optional human-readable name for this workload.
    """

    batch_size: int = 1
    prompt_length: int = 128
    gen_length: int = 128
    num_iterations: int = 10
    name: Optional[str] = None

    def __post_init__(self) -> None:
        """Validate workload parameters after initialization."""
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}")
        if self.prompt_length < 1:
            raise ValueError(f"prompt_length must be >= 1, got {self.prompt_length}")
        if self.gen_length < 1:
            raise ValueError(f"gen_length must be >= 1, got {self.gen_length}")
        if self.num_iterations < 1:
            raise ValueError(
                f"num_iterations must be >= 1, got {self.num_iterations}"
            )

    def to_dict(self) -> dict:
        """Serialize to dictionary."""
        return {
            "batch_size": self.batch_size,
            "prompt_length": self.prompt_length,
            "gen_length": self.gen_length,
            "num_iterations": self.num_iterations,
            "name": self.name,
        }

    @classmethod
    def from_dict(cls, data: dict) -> Workload:
        """Create from dictionary."""
        return cls(
            batch_size=data.get("batch_size", 1),
            prompt_length=data.get("prompt_length", 128),
            gen_length=data.get("gen_length", 128),
            num_iterations=data.get("num_iterations", 10),
            name=data.get("name"),
        )

    def total_tokens(self) -> int:
        """Total number of tokens processed."""
        return self.prompt_length + self.gen_length

    def __str__(self) -> str:
        name_str = f" ({self.name})" if self.name else ""
        return (
            f"Workload{name_str}: "
            f"batch={self.batch_size}, "
            f"prompt={self.prompt_length}, "
            f"gen={self.gen_length}, "
            f"iters={self.num_iterations}"
        )


class WorkloadPreset(Enum):
    """Predefined workload presets for quick benchmarking."""

    DEBUG = Workload(
        batch_size=1,
        prompt_length=16,
        gen_length=16,
        num_iterations=2,
        name="debug",
    )
    SMALL = Workload(
        batch_size=1,
        prompt_length=64,
        gen_length=64,
        num_iterations=10,
        name="small",
    )
    MEDIUM = Workload(
        batch_size=2,
        prompt_length=256,
        gen_length=256,
        num_iterations=20,
        name="medium",
    )
    LARGE = Workload(
        batch_size=4,
        prompt_length=512,
        gen_length=512,
        num_iterations=30,
        name="large",
    )
    XLARGE = Workload(
        batch_size=8,
        prompt_length=1024,
        gen_length=1024,
        num_iterations=40,
        name="xlarge",
    )

    @classmethod
    def from_name(cls, name: str) -> Workload:
        """Get a workload preset by name (case-insensitive).

        Args:
            name: One of 'debug', 'small', 'medium', 'large', 'xlarge'.

        Returns:
            The matching Workload instance.

        Raises:
            ValueError: If the name is not a valid preset.
        """
        name_lower = name.lower().strip()
        for preset in cls:
            if preset.value.name == name_lower:
                return preset.value
        valid = [p.value.name for p in cls]
        raise ValueError(
            f"Unknown workload preset '{name}'. Valid options: {valid}"
        )


class WorkloadSuite:
    """Generates collections of workloads for comprehensive benchmarking.

    Can create parameter sweeps (e.g., vary batch size or prompt length)
    for scaling tests.
    """

    def __init__(self, workloads: Optional[List[Workload]] = None) -> None:
        """Initialize a workload suite.

        Args:
            workloads: Initial list of workloads. If None, starts empty.
        """
        self._workloads: List[Workload] = list(workloads) if workloads else []

    @property
    def workloads(self) -> List[Workload]:
        """Get the list of workloads."""
        return list(self._workloads)

    def add(self, workload: Workload) -> WorkloadSuite:
        """Add a workload to the suite.

        Args:
            workload: The workload to add.

        Returns:
            Self for chaining.
        """
        self._workloads.append(workload)
        return self

    def add_preset(self, preset: WorkloadPreset) -> WorkloadSuite:
        """Add a workload preset to the suite.

        Args:
            preset: The preset to add.

        Returns:
            Self for chaining.
        """
        self._workloads.append(preset.value)
        return self

    @classmethod
    def from_presets(cls, presets: List[WorkloadPreset]) -> WorkloadSuite:
        """Create a suite from a list of presets.

        Args:
            presets: List of presets to include.

        Returns:
            A new WorkloadSuite instance.
        """
        suite = cls()
        for preset in presets:
            suite.add_preset(preset)
        return suite

    @classmethod
    def scaling_sweep(
        cls,
        base_workload: Optional[Workload] = None,
        batch_sizes: Optional[List[int]] = None,
        prompt_lengths: Optional[List[int]] = None,
        gen_lengths: Optional[List[int]] = None,
    ) -> WorkloadSuite:
        """Create a suite that sweeps over one or more parameters.

        At least one sweep dimension must be provided. Multiple dimensions
        will produce all combinations (Cartesian product).

        Args:
            base_workload: Base workload to copy parameters from.
            batch_sizes: List of batch sizes to sweep.
            prompt_lengths: List of prompt lengths to sweep.
            gen_lengths: List of generation lengths to sweep.

        Returns:
            A new WorkloadSuite with all combinations.

        Raises:
            ValueError: If no sweep dimensions are provided.
        """
        if not any([batch_sizes, prompt_lengths, gen_lengths]):
            raise ValueError(
                "At least one sweep dimension (batch_sizes, prompt_lengths, "
                "gen_lengths) must be provided."
            )

        base = base_workload or Workload()
        suites = []

        batch_sizes = batch_sizes or [base.batch_size]
        prompt_lengths = prompt_lengths or [base.prompt_length]
        gen_lengths = gen_lengths or [base.gen_length]

        for bs in batch_sizes:
            for pl in prompt_lengths:
                for gl in gen_lengths:
                    name = f"bs{bs}_p{pl}_g{gl}"
                    suites.append(
                        Workload(
                            batch_size=bs,
                            prompt_length=pl,
                            gen_length=gl,
                            num_iterations=base.num_iterations,
                            name=name,
                        )
                    )

        return cls(suites)

    def to_dict(self) -> List[dict]:
        """Serialize all workloads to a list of dictionaries."""
        return [w.to_dict() for w in self._workloads]

    def __len__(self) -> int:
        return len(self._workloads)

    def __getitem__(self, index: int) -> Workload:
        return self._workloads[index]

    def __iter__(self):
        return iter(self._workloads)

    def __str__(self) -> str:
        if not self._workloads:
            return "WorkloadSuite (empty)"
        lines = [f"WorkloadSuite ({len(self._workloads)} workloads):"]
        for w in self._workloads:
            lines.append(f"  - {w}")
        return "\n".join(lines)
