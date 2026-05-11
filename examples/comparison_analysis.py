#!/usr/bin/env python
"""Example: Compare multiple benchmark runs and analyze results."""

import sys
import os

# Add the src directory to the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from llm_perf_bench.backends import MockBackend, BackendConfig
from llm_perf_bench.benchmark import BenchmarkRunner
from llm_perf_bench.analysis.comparison import RunComparer
from llm_perf_bench.analysis.statistics import StatisticsAnalyzer
from llm_perf_bench.workloads import WorkloadPreset, WorkloadSuite


def main():
    """Run multiple benchmarks and compare them."""
    print("=" * 60)
    print("LLM Inference Benchmark Suite - Comparison Analysis")
    print("=" * 60)
    print()

    # Create workloads of different sizes
    suite = WorkloadSuite()
    suite.add_preset(WorkloadPreset.SMALL)
    suite.add_preset(WorkloadPreset.MEDIUM)

    results = []
    names = []

    for i, workload in enumerate(suite):
        # Use different latency profiles for variety
        base_latency = 0.001 * (1 + i * 0.5)  # Increase latency for larger workloads
        backend = MockBackend(
            base_latency_per_token=base_latency,
            ttft_base=0.005 * (1 + i),
        )

        runner = BenchmarkRunner(
            backend=backend,
            workload=workload,
            num_warmup=1,
        )

        name = workload.name or f"workload_{i}"
        print(f"Running benchmark: {name}...")
        result = runner.run()
        results.append(result)
        names.append(name)

        print(f"  Tokens/s: {result.metrics.tokens_per_second:.2f}")
        print(f"  TTFT:     {result.metrics.time_to_first_token * 1000:.2f}ms")
        print()

        runner.cleanup()

    # Compare results
    print("=" * 60)
    print("COMPARISON ANALYSIS")
    print("=" * 60)
    print()

    # Pairwise comparison
    comparisons = RunComparer.compare_all(results, names)
    for key, comp in comparisons.items():
        print(f"--- {key} ---")
        if comp.speedups:
            for metric, ratio in comp.speedups.items():
                print(f"  Speedup in {metric}: {ratio:.2f}x")
        if comp.regressions:
            for metric, ratio in comp.regressions.items():
                print(f"  Regression in {metric}: {ratio:.2f}x")
        print()

    # Throughput ranking
    print("--- Throughput Ranking ---")
    ranked = RunComparer.rank_by_throughput(results, names)
    for rank, (name, tps) in enumerate(ranked, 1):
        print(f"  {rank}. {name}: {tps:.2f} tokens/s")
    print()

    # Statistical analysis
    print("--- Statistical Analysis ---")
    for i, (name, result) in enumerate(zip(names, results)):
        summary = StatisticsAnalyzer.summary(result)
        print(f"  {name}:")
        print(f"    Mean latency:  {summary['mean_latency_ms']:.2f}ms")
        print(f"    P95 latency:   {summary['p95_latency_ms']:.2f}ms")
        print(f"    CV:            {summary['coefficient_of_variation']:.4f}")

        stability = StatisticsAnalyzer.analyze_stability(result)
        print(f"    Stability:     {stability['stability']}")
        print()

    print("Comparison analysis complete!")


if __name__ == "__main__":
    main()
