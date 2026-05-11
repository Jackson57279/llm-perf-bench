# LLM Inference Benchmark Suite

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)
[![Tests](https://img.shields.io/badge/tests-passing-brightgreen.svg)](tests/)

> **Measure what matters.** A professional benchmarking framework for LLM inference performance across backends, workloads, and hardware configurations.

---

## Overview

The LLM Inference Benchmark Suite provides a standardized, extensible framework for measuring and comparing LLM inference performance. It supports multiple backends, configurable workloads, comprehensive metrics collection, and beautiful reporting — all designed for production use.

### Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                         CLI (argparse)                       │
│              run | compare | list                            │
└──────────┬──────────────────────────────────────┬───────────┘
           │                                      │
    ┌──────▼──────┐                       ┌───────▼────────┐
    │ Benchmark   │                       │   Analysis     │
    │ Runner      │──────────────────────►│  • Statistics  │
    │             │                       │  • Comparison  │
    └──────┬──────┘                       └───────┬────────┘
           │                                      │
    ┌──────▼──────────────────────────────────────▼───────┐
    │                   Core Metrics                      │
    │  • Tokens/sec │ TTFT │ Latency │ Memory │ System    │
    └──────┬──────────────────────────────────────┬───────┘
           │                                      │
    ┌──────▼──────┐                       ┌───────▼────────┐
    │  Backends   │                       │   Reporting    │
    │  • PyTorch  │                       │  • JSON        │
    │  • Mock     │                       │  • Markdown    │
    │  • Custom   │                       │  • HTML+Charts │
    └─────────────┘                       └────────────────┘
```

### Key Features

- **Multiple Backends** — PyTorch (HuggingFace), Mock (for testing), and easy-to-extend interface
- **Comprehensive Metrics** — tokens/second, time-to-first-token, latency percentiles (P50/P90/P95/P99), memory usage
- **Configurable Workloads** — Preset configurations (debug/small/medium/large/xlarge) + custom parameter sweeps
- **Rich Reporting** — JSON for machine parsing, Markdown for documentation, HTML with embedded charts
- **Statistical Analysis** — Confidence intervals, outlier detection, stability assessment
- **System Monitoring** — CPU, RAM, swap, disk I/O tracking during benchmarks
- **Professional CLI** — Subcommands, config files, logging, progress bars

---

## Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/example/llm-perf-bench.git
cd llm-perf-bench

# Install with uv (recommended)
uv sync

# Or install with pip
pip install -e .
```

### Run Your First Benchmark

```bash
# List available workloads and backends
llm-perf list workloads
llm-perf list backends

# Run a quick benchmark with the mock backend
llm-perf run --backend mock --workload small

# Run with PyTorch backend (requires a real model)
llm-perf run --model facebook/opt-125m --backend pytorch --workload medium

# Generate an HTML report
llm-perf run --backend mock --workload small --format html -o report.html

# Compare two benchmark results
llm-perf compare result1.json result2.json
```

### Python API

```python
from llm_perf_bench.backends import MockBackend
from llm_perf_bench.benchmark import BenchmarkRunner
from llm_perf_bench.workloads import WorkloadPreset
from llm_perf_bench.reporting import HtmlReporter

# Create backend
backend = MockBackend()

# Configure workload
workload = WorkloadPreset.MEDIUM.value

# Run benchmark
runner = BenchmarkRunner(backend=backend, workload=workload)
result = runner.run()

# Generate HTML report
reporter = HtmlReporter(output_path="report.html")
reporter.save(result)

# Cleanup
runner.cleanup()
```

---

## CLI Reference

### `llm-perf run`

Run an inference benchmark.

```
Usage: llm-perf run [OPTIONS]

Options:
  -m, --model TEXT          Model name or path [default: facebook/opt-125m]
  -b, --backend TEXT        Backend to use [default: mock] (pytorch, mock)
  -w, --workload TEXT       Workload preset (debug, small, medium, large, xlarge)
  --batch-size INTEGER      Batch size (overrides preset)
  --prompt-length INTEGER   Prompt length in tokens (overrides preset)
  --gen-length INTEGER      Generation length in tokens (overrides preset)
  -n, --iterations INTEGER  Number of iterations (overrides preset)
  --warmup INTEGER          Number of warmup iterations [default: 2]
  --device TEXT             Device (auto, cpu, cuda, mps) [default: auto]
  --torch-dtype TEXT        Torch dtype [default: float32]
  -f, --format TEXT         Output format (text, json, markdown, html)
  -o, --output FILE         Output file path
  --config FILE             Path to YAML/JSON config file
  -v, --verbose            Enable debug logging
  --help                   Show this message
```

### `llm-perf compare`

Compare two or more benchmark result files.

```
Usage: llm-perf compare [OPTIONS] FILES...

Options:
  -f, --format TEXT   Output format (text, json) [default: text]
  -o, --output FILE   Output file path
  --help             Show this message
```

### `llm-perf list`

List available configurations.

```
Usage: llm-perf list {workloads|backends|formats}
```

### Configuration Files

You can use YAML or JSON config files for complex benchmark setups:

```yaml
# benchmark_config.yaml
model: facebook/opt-125m
backend: mock
workload: medium
warmup: 3
format: html
output: results/report.html
```

```bash
llm-perf run --config benchmark_config.yaml
```

---

## Workload Presets

| Preset   | Batch Size | Prompt Length | Gen Length | Iterations | Use Case               |
|----------|-----------|---------------|------------|------------|------------------------|
| `debug`  | 1         | 16            | 16         | 2          | Quick smoke test       |
| `small`  | 1         | 64            | 64         | 10         | Fast iteration         |
| `medium` | 2         | 256           | 256        | 20         | Standard benchmark     |
| `large`  | 4         | 512           | 512        | 30         | Production-like load   |
| `xlarge` | 8         | 1024          | 1024       | 40         | Stress testing         |

---

## Metrics

The framework collects the following performance metrics:

| Metric                | Description                              | Unit               |
|-----------------------|------------------------------------------|--------------------|
| `tokens_per_second`   | Generated tokens per second (throughput)  | tokens/s           |
| `time_to_first_token` | Latency until the first output token      | seconds            |
| `P50 latency`         | Median per-step latency                  | seconds            |
| `P90 latency`         | 90th percentile latency                  | seconds            |
| `P95 latency`         | 95th percentile latency                  | seconds            |
| `P99 latency`         | 99th percentile latency                  | seconds            |
| `memory_peak`         | Peak memory usage                        | bytes              |
| `total_time`          | Total benchmark duration                 | seconds            |

---

## Extending with Custom Backends

You can add support for any inference engine by implementing the `BaseBackend` interface:

```python
from llm_perf_bench.backends.base import BaseBackend, BackendConfig

class MyCustomBackend(BaseBackend):
    def load_model(self) -> None:
        # Load your model
        pass

    def generate(self, prompt, max_new_tokens=128, **kwargs):
        # Run inference and return results dict with:
        # - text: generated text
        # - num_input_tokens: int
        # - num_output_tokens: int
        # - latencies: list of per-step timings
        # - time_to_first_token: float
        pass

    def unload_model(self) -> None:
        # Free resources
        pass
```

Then register it in the CLI:

```python
# In cli.py, add to BACKENDS dict:
BACKENDS["mybackend"] = MyCustomBackend
```

---

## API Reference

### `llm_perf_bench.benchmark`

| Class              | Description                                |
|--------------------|--------------------------------------------|
| `BenchmarkRunner`  | Main driver for executing benchmarks       |
| `BenchmarkResult`  | Container for all benchmark output data    |

### `llm_perf_bench.metrics`

| Class                | Description                             |
|----------------------|-----------------------------------------|
| `PerformanceMetrics` | Data class for all performance metrics  |
| `MetricsCollector`   | Real-time metrics collection during runs|

### `llm_perf_bench.workloads`

| Class              | Description                              |
|--------------------|------------------------------------------|
| `Workload`         | Single workload configuration            |
| `WorkloadPreset`   | Pre-defined workload templates           |
| `WorkloadSuite`    | Collections and sweeps of workloads      |

### `llm_perf_bench.backends`

| Class              | Description                              |
|--------------------|------------------------------------------|
| `BaseBackend`      | Abstract backend interface               |
| `BackendConfig`    | Configuration for backends               |
| `PyTorchBackend`   | HuggingFace Transformers backend         |
| `MockBackend`      | Simulated backend for testing            |

### `llm_perf_bench.reporting`

| Class              | Description                              |
|--------------------|------------------------------------------|
| `BaseReporter`     | Abstract reporter interface              |
| `JsonReporter`     | Structured JSON output                   |
| `MarkdownReporter` | Markdown tables and summaries            |
| `HtmlReporter`     | Self-contained HTML with matplotlib charts|

### `llm_perf_bench.analysis`

| Class                 | Description                              |
|-----------------------|------------------------------------------|
| `StatisticsAnalyzer`  | Statistical analysis and confidence intervals |
| `RunComparer`         | Compare multiple benchmark runs          |

### `llm_perf_bench.profiling`

| Class              | Description                              |
|--------------------|------------------------------------------|
| `MemoryProfiler`   | Track memory usage over time             |
| `LatencyProfiler`  | Measure operation latencies              |
| `SystemProfiler`   | System resource usage (CPU, RAM, swap)   |

### `llm_perf_bench.monitoring`

| Class              | Description                              |
|--------------------|------------------------------------------|
| `SystemMonitor`    | Background thread for system monitoring  |
| `ProgressTracker`  | tqdm-based progress bars                 |

---

## Development

### Setup

```bash
# Clone and install with dev dependencies
git clone https://github.com/example/llm-perf-bench.git
cd llm-perf-bench
uv sync --group dev

# Or with pip
pip install -e ".[dev]"
```

### Running Tests

```bash
# Run all tests
uv run pytest tests/ -v

# Run with coverage
uv run pytest tests/ --cov=src/llm_perf_bench --cov-report=term-missing
```

### Code Quality

```bash
# Linting
uv run ruff check src/

# Type checking
uv run mypy src/
```

### Project Structure

```
llm-perf-bench/
├── src/
│   └── llm_perf_bench/
│       ├── __init__.py          # Package init, version
│       ├── cli.py               # CLI entry point (argparse)
│       ├── benchmark.py         # Core benchmark runner
│       ├── metrics.py           # Performance metrics
│       ├── workloads.py         # Workload definitions
│       ├── profiling.py         # Memory & latency profiling
│       ├── backends/            # Inference backends
│       │   ├── base.py          # Abstract backend interface
│       │   ├── pytorch.py       # HuggingFace PyTorch
│       │   └── mock.py          # Mock for testing
│       ├── reporting/           # Report generators
│       │   ├── base.py          # Abstract reporter
│       │   ├── json_reporter.py
│       │   ├── markdown_reporter.py
│       │   └── html_reporter.py # HTML with base64 charts
│       ├── analysis/            # Data analysis
│       │   ├── statistics.py    # Stats & confidence intervals
│       │   └── comparison.py    # Run comparison
│       └── monitoring/          # System monitoring
│           ├── system_monitor.py
│           └── progress.py      # tqdm progress bars
├── tests/                       # Comprehensive test suite
├── examples/                    # Usage examples
├── pyproject.toml               # Modern Python packaging
└── README.md
```

---

## Contributing

1. Fork the repository
2. Create a feature branch
3. Implement your changes
4. Add tests for any new functionality
5. Ensure all tests pass: `uv run pytest tests/ -v`
6. Submit a pull request

### Guidelines

- Type hints everywhere
- Google-style docstrings
- Keep functions focused and under 50 lines where possible
- Add tests for all new functionality
- Run ruff and mypy before submitting

---

## License

MIT License. See [LICENSE](LICENSE) for details.

---

## Citation

If you use this benchmark suite in your research, please cite:

```bibtex
@software{llm_perf_bench,
  title = {LLM Inference Benchmark Suite},
  year = {2024},
  url = {https://github.com/example/llm-perf-bench}
}
```
