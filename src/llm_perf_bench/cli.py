"""Main CLI entry point for the LLM Inference Benchmark Suite.

Provides subcommands:
  run     - Run a benchmark
  compare - Compare two or more benchmark results
  list    - List available workloads and backends
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from typing import Any, Dict, List, Optional

import yaml

from llm_perf_bench import __version__
from llm_perf_bench.backends import BackendConfig, MockBackend, PyTorchBackend
from llm_perf_bench.benchmark import BenchmarkResult, BenchmarkRunner
from llm_perf_bench.reporting import (
    HtmlReporter,
    JsonReporter,
    MarkdownReporter,
)
from llm_perf_bench.workloads import WorkloadPreset, WorkloadSuite

logger = logging.getLogger(__name__)

# Supported backends
BACKENDS = {
    "pytorch": PyTorchBackend,
    "mock": MockBackend,
}


def _setup_logging(verbose: bool = False) -> None:
    """Configure logging with appropriate verbosity.

    Args:
        verbose: If True, set log level to DEBUG.
    """
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stderr,
    )


def _load_config(config_path: str) -> Dict[str, Any]:
    """Load benchmark configuration from a YAML/JSON file.

    Args:
        config_path: Path to config file (.yaml, .yml, or .json).

    Returns:
        Configuration dictionary.

    Raises:
        FileNotFoundError: If config file doesn't exist.
        ValueError: If file format is not supported.
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")

    _, ext = os.path.splitext(config_path)
    with open(config_path, "r") as f:
        if ext in (".yaml", ".yml"):
            return yaml.safe_load(f)
        elif ext == ".json":
            return json.load(f)
        else:
            raise ValueError(
                f"Unsupported config format: {ext}. Use .yaml, .yml, or .json"
            )


def _create_backend(args: argparse.Namespace) -> Any:
    """Create a backend instance from CLI arguments or config.

    Args:
        args: Parsed command-line arguments.

    Returns:
        An initialized backend instance.
    """
    backend_name = args.backend.lower().strip()

    if backend_name not in BACKENDS:
        print(
            f"Error: Unknown backend '{backend_name}'. "
            f"Available: {', '.join(BACKENDS.keys())}",
            file=sys.stderr,
        )
        sys.exit(1)

    config = BackendConfig(
        model_name=args.model,
        device=getattr(args, "device", "auto"),
        torch_dtype=getattr(args, "torch_dtype", "float32"),
        device_map=getattr(args, "device_map", None),
        trust_remote_code=getattr(args, "trust_remote_code", False),
    )

    backend_class = BACKENDS[backend_name]
    return backend_class(config)


def _run_benchmark(args: argparse.Namespace) -> None:
    """Execute a benchmark run.

    Args:
        args: Parsed command-line arguments.
    """
    # Determine workload
    if args.workload_preset:
        workload = WorkloadPreset.from_name(args.workload_preset)
        if args.batch_size:
            workload.batch_size = args.batch_size
        if args.prompt_length:
            workload.prompt_length = args.prompt_length
        if args.gen_length:
            workload.gen_length = args.gen_length
        if args.iterations:
            workload.num_iterations = args.iterations
    else:
        from llm_perf_bench.workloads import Workload

        workload = Workload(
            batch_size=args.batch_size or 1,
            prompt_length=args.prompt_length or 128,
            gen_length=args.gen_length or 128,
            num_iterations=args.iterations or 10,
            name="custom",
        )

    print(f"Workload: {workload}")
    print(f"Backend:  {args.backend}")
    print(f"Model:    {args.model}")
    print(f"Device:   {getattr(args, 'device', 'auto')}")
    print()

    # Create backend
    backend = _create_backend(args)
    print(f"Loading model...")
    backend.load_model()

    try:
        # Run benchmark
        runner = BenchmarkRunner(
            backend=backend,
            workload=workload,
            num_warmup=args.warmup,
        )

        result = runner.run()

        # Output results
        print()
        print("=" * 60)
        print("BENCHMARK RESULTS")
        print("=" * 60)
        print()

        # Determine output format
        if args.format == "json":
            reporter = JsonReporter(
                output_path=args.output,
                include_raw_latencies=args.verbose,
            )
            report = reporter.report(result)
        elif args.format == "markdown":
            reporter = MarkdownReporter(output_path=args.output)
            report = reporter.report(result)
        elif args.format == "html":
            reporter = HtmlReporter(output_path=args.output)
            report = reporter.report(result)
        else:
            report = str(result.metrics)

        if args.output:
            reporter.save(result)
            print(f"Report saved to: {args.output}")
        else:
            print(report)

    finally:
        backend.unload_model()


def _compare_results(args: argparse.Namespace) -> None:
    """Compare multiple benchmark result files.

    Args:
        args: Parsed command-line arguments.
    """
    from llm_perf_bench.analysis.comparison import RunComparer
    from llm_perf_bench.analysis.statistics import StatisticsAnalyzer

    results: List[BenchmarkResult] = []
    names: List[str] = []

    for filepath in args.files:
        with open(filepath, "r") as f:
            data = json.load(f)

        # Handle both single results and result lists
        if "results" in data:
            for r_data in data["results"]:
                results.append(BenchmarkResult.from_dict(r_data))
                names.append(f"{os.path.basename(filepath)}")
        else:
            results.append(BenchmarkResult.from_dict(data))
            names.append(os.path.basename(filepath))

    if len(results) < 2:
        print(
            "Error: Need at least 2 results to compare. "
            "Provide multiple JSON files or a file with multiple results.",
            file=sys.stderr,
        )
        sys.exit(1)

    # Compute comparisons
    comparisons = RunComparer.compare_all(results, names)

    # Print comparison results
    print("=" * 60)
    print("BENCHMARK COMPARISON")
    print("=" * 60)
    print()

    for key, comp in comparisons.items():
        print(f"--- {key} ---")
        print(str(comp))
        print()

    # Print ranking
    print("--- Throughput Ranking ---")
    ranked = RunComparer.rank_by_throughput(results, names)
    for i, (name, tps) in enumerate(ranked, 1):
        print(f"  {i}. {name}: {tps:.2f} tokens/s")

    # Output comparison results
    if args.format == "json":
        comparison_data = {
            "comparisons": {
                key: {
                    "speedups": comp.speedups,
                    "regressions": comp.regressions,
                    "details": comp.details,
                }
                for key, comp in comparisons.items()
            },
            "ranking": [
                {"name": name, "tokens_per_second": tps}
                for name, tps in ranked
            ],
        }
        output = json.dumps(comparison_data, indent=2)
        if args.output:
            with open(args.output, "w") as f:
                f.write(output)
            print(f"\nComparison saved to: {args.output}")
        else:
            print(f"\n{output}")


def _list_items(args: argparse.Namespace) -> None:
    """List available workloads, backends, or output formats.

    Args:
        args: Parsed command-line arguments.
    """
    what = args.list_type.lower().strip()

    if what == "workloads":
        print("Available Workload Presets:")
        print("=" * 40)
        for preset in WorkloadPreset:
            w = preset.value
            print(f"  {w.name:10s} - {w}")
        print()
        print("Use with: llm-perf run --workload <name>")

    elif what == "backends":
        print("Available Backends:")
        print("=" * 40)
        for name, cls in BACKENDS.items():
            print(f"  {name:12s} - {cls.__doc__ or 'No description'}")
        print()
        print("Use with: llm-perf run --backend <name>")

    elif what == "formats":
        print("Available Output Formats:")
        print("=" * 40)
        print("  json      - Structured JSON output")
        print("  markdown  - Markdown tables")
        print("  html      - Self-contained HTML with charts")
        print()
        print("Use with: llm-perf run --format <name>")

    else:
        print(
            f"Error: Unknown list type '{what}'. "
            f"Use: workloads, backends, or formats",
            file=sys.stderr,
        )
        sys.exit(1)


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser.

    Returns:
        Configured argparse.ArgumentParser instance.
    """
    parser = argparse.ArgumentParser(
        prog="llm-perf",
        description="LLM Inference Benchmark Suite - Measure LLM inference performance",
        epilog=(
            "Examples:\n"
            "  llm-perf run --model facebook/opt-125m --backend pytorch --workload medium\n"
            "  llm-perf run --model gpt2 --backend pytorch --workload small --format html -o report.html\n"
            "  llm-perf compare result1.json result2.json\n"
            "  llm-perf list workloads\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--version",
        action="version",
        version=f"llm-perf {__version__}",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable verbose (debug) logging",
    )

    subparsers = parser.add_subparsers(
        dest="command",
        help="Available commands",
    )

    # --- run subcommand ---
    run_parser = subparsers.add_parser(
        "run",
        help="Run a benchmark",
        description="Run an LLM inference benchmark with the specified configuration.",
    )
    run_parser.add_argument(
        "-m", "--model",
        default="facebook/opt-125m",
        help="Model name or path (default: facebook/opt-125m)",
    )
    run_parser.add_argument(
        "-b", "--backend",
        default="mock",
        choices=list(BACKENDS.keys()),
        help=f"Backend to use (default: mock). Choices: {', '.join(BACKENDS.keys())}",
    )
    run_parser.add_argument(
        "-w", "--workload",
        dest="workload_preset",
        default=None,
        choices=[p.value.name for p in WorkloadPreset],
        help="Workload preset",
    )
    run_parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Batch size (overrides preset)",
    )
    run_parser.add_argument(
        "--prompt-length",
        type=int,
        default=None,
        help="Prompt length in tokens (overrides preset)",
    )
    run_parser.add_argument(
        "--gen-length",
        type=int,
        default=None,
        help="Generation length in tokens (overrides preset)",
    )
    run_parser.add_argument(
        "-n", "--iterations",
        type=int,
        default=None,
        help="Number of iterations (overrides preset)",
    )
    run_parser.add_argument(
        "--warmup",
        type=int,
        default=2,
        help="Number of warmup iterations (default: 2)",
    )
    run_parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda", "mps"],
        help="Device to run on (default: auto)",
    )
    run_parser.add_argument(
        "--torch-dtype",
        default="float32",
        choices=["float16", "bfloat16", "float32", "auto"],
        help="Torch dtype (default: float32)",
    )
    run_parser.add_argument(
        "--device-map",
        default=None,
        help="Device map strategy (e.g., 'auto', 'sequential')",
    )
    run_parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Trust remote code in HuggingFace models",
    )
    run_parser.add_argument(
        "-f", "--format",
        default="text",
        choices=["text", "json", "markdown", "html"],
        help="Output format (default: text)",
    )
    run_parser.add_argument(
        "-o", "--output",
        default=None,
        help="Output file path",
    )
    run_parser.add_argument(
        "--config",
        default=None,
        help="Path to YAML/JSON config file",
    )

    # --- compare subcommand ---
    compare_parser = subparsers.add_parser(
        "compare",
        help="Compare benchmark results",
        description="Compare two or more benchmark result JSON files.",
    )
    compare_parser.add_argument(
        "files",
        nargs="+",
        help="Benchmark result JSON files to compare",
    )
    compare_parser.add_argument(
        "-f", "--format",
        default="text",
        choices=["text", "json"],
        help="Output format (default: text)",
    )
    compare_parser.add_argument(
        "-o", "--output",
        default=None,
        help="Output file path",
    )

    # --- list subcommand ---
    list_parser = subparsers.add_parser(
        "list",
        help="List available configurations",
        description="List available workloads, backends, or output formats.",
    )
    list_parser.add_argument(
        "list_type",
        choices=["workloads", "backends", "formats"],
        help="Type of items to list",
    )

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """Main entry point for the CLI.

    Args:
        argv: Command-line arguments (defaults to sys.argv[1:]).

    Returns:
        Exit code (0 for success, 1 for errors).
    """
    parser = build_parser()
    args = parser.parse_args(argv)

    _setup_logging(verbose=args.verbose)

    if args.command is None:
        parser.print_help()
        return 1

    try:
        if args.command == "run":
            # Load config file if provided
            if getattr(args, "config", None):
                config = _load_config(args.config)
                for key, value in config.items():
                    if hasattr(args, key) and getattr(args, key) is None:
                        setattr(args, key, value)

            _run_benchmark(args)

        elif args.command == "compare":
            _compare_results(args)

        elif args.command == "list":
            _list_items(args)

    except KeyboardInterrupt:
        print("\nBenchmark interrupted by user.", file=sys.stderr)
        return 130
    except Exception as e:
        logger.error(f"Error: {e}", exc_info=args.verbose)
        print(f"Error: {e}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
