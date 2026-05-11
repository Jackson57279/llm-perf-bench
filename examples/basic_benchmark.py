#!/usr/bin/env python
"""Basic example: Run a benchmark with the mock backend and print results."""

import sys
import os

# Add the src directory to the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from llm_perf_bench.backends import MockBackend
from llm_perf_bench.benchmark import BenchmarkRunner
from llm_perf_bench.reporting import JsonReporter, MarkdownReporter
from llm_perf_bench.workloads import Workload, WorkloadPreset


def main():
    """Run a simple benchmark and print results."""
    print("=" * 60)
    print("LLM Inference Benchmark Suite - Basic Example")
    print("=" * 60)
    print()

    # Create a mock backend (simulates inference without a real model)
    backend = MockBackend(
        base_latency_per_token=0.002,  # 2ms per token
        ttft_base=0.01,                 # 10ms TTFT
    )

    # Use the SMALL workload preset
    workload = WorkloadPreset.SMALL.value
    print(f"Workload: {workload}")
    print(f"Backend:  MockBackend (simulated)")
    print()

    # Create and run the benchmark
    runner = BenchmarkRunner(
        backend=backend,
        workload=workload,
        num_warmup=2,
    )

    print("Running benchmark...")
    result = runner.run()

    # Print results
    print()
    print("=" * 60)
    print("RESULTS")
    print("=" * 60)
    print()
    print(result.metrics)

    # Generate JSON report
    json_report = JsonReporter()
    json_output = json_report.report(result)
    print()
    print("JSON Report (first 500 chars):")
    print("-" * 40)
    print(json_output[:500] + "...")

    # Generate Markdown report
    md_report = MarkdownReporter()
    md_output = md_report.report(result)
    print()
    print("Markdown Report:")
    print("-" * 40)
    print(md_output)

    # Cleanup
    runner.cleanup()
    print()
    print("Benchmark completed successfully!")


if __name__ == "__main__":
    main()
