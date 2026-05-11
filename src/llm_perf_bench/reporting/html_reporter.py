"""Beautiful self-contained HTML report generator with embedded charts."""

from __future__ import annotations

import base64
import io
import logging
from datetime import datetime
from typing import Any, Dict, List, Optional, Union

import numpy as np

from llm_perf_bench.benchmark import BenchmarkResult
from llm_perf_bench.reporting.base import BaseReporter

logger = logging.getLogger(__name__)

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    logger.warning("matplotlib not available; HTML charts will not be generated")


class HtmlReporter(BaseReporter):
    """Generates a self-contained HTML report with embedded charts.

    All images are base64-encoded directly in the HTML so the report
    is fully portable without external dependencies.
    """

    def __init__(self, output_path: Optional[str] = None) -> None:
        """Initialize the HTML reporter.

        Args:
            output_path: Optional file path to write the HTML output.
        """
        super().__init__(output_path)

    def report(self, result: Union[BenchmarkResult, List[BenchmarkResult]]) -> str:
        """Generate a complete HTML report.

        Args:
            result: Single result or list of results.

        Returns:
            Self-contained HTML string.
        """
        results = self._ensure_list(result)

        charts_html = ""
        if HAS_MATPLOTLIB:
            charts_html = self._generate_charts(results)
        else:
            charts_html = (
                "<div class='warning'>"
                "<p>matplotlib not available. Install with: pip install matplotlib</p>"
                "</div>"
            )

        summary_table = self._build_summary_table(results)
        details = self._build_details(results)

        html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>LLM Inference Benchmark Report</title>
<style>
  :root {{
    --bg: #0f172a;
    --surface: #1e293b;
    --surface2: #334155;
    --text: #f1f5f9;
    --text2: #94a3b8;
    --accent: #3b82f6;
    --accent2: #60a5fa;
    --green: #22c55e;
    --red: #ef4444;
    --orange: #f97316;
    --border: #475569;
  }}
  * {{ margin: 0; padding: 0; box-sizing: border-box; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.6;
    padding: 2rem;
  }}
  .container {{ max-width: 1200px; margin: 0 auto; }}
  h1 {{ font-size: 2rem; font-weight: 700; margin-bottom: 0.5rem; color: var(--accent2); }}
  h2 {{ font-size: 1.5rem; font-weight: 600; margin: 2rem 0 1rem; color: var(--text); }}
  h3 {{ font-size: 1.2rem; font-weight: 600; margin: 1.5rem 0 0.75rem; color: var(--text); }}
  .subtitle {{ color: var(--text2); margin-bottom: 2rem; }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 1rem 0;
    background: var(--surface);
    border-radius: 8px;
    overflow: hidden;
  }}
  th, td {{
    padding: 0.75rem 1rem;
    text-align: left;
    border-bottom: 1px solid var(--border);
  }}
  th {{ background: var(--surface2); font-weight: 600; color: var(--text2); text-transform: uppercase; font-size: 0.8rem; letter-spacing: 0.05em; }}
  td {{ font-size: 0.95rem; }}
  tr:hover td {{ background: rgba(255,255,255,0.03); }}
  .card {{
    background: var(--surface);
    border-radius: 12px;
    padding: 1.5rem;
    margin: 1rem 0;
    border: 1px solid var(--border);
  }}
  .card h3 {{ margin-top: 0; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 1rem; margin: 1rem 0; }}
  .stat {{
    background: var(--surface);
    border-radius: 8px;
    padding: 1.25rem;
    text-align: center;
    border: 1px solid var(--border);
  }}
  .stat-value {{ font-size: 2rem; font-weight: 700; color: var(--accent2); }}
  .stat-label {{ font-size: 0.85rem; color: var(--text2); margin-top: 0.25rem; }}
  .chart {{ margin: 1.5rem 0; text-align: center; }}
  .chart img {{ max-width: 100%; height: auto; border-radius: 8px; }}
  .warning {{
    background: #422006;
    border: 1px solid var(--orange);
    border-radius: 8px;
    padding: 1rem;
    margin: 1rem 0;
    color: #fbbf24;
  }}
  .badge {{
    display: inline-block;
    padding: 0.2rem 0.6rem;
    border-radius: 4px;
    font-size: 0.75rem;
    font-weight: 600;
    margin-left: 0.5rem;
  }}
  .badge-green {{ background: #166534; color: var(--green); }}
  .badge-blue {{ background: #1e3a5f; color: var(--accent2); }}
  footer {{ margin-top: 3rem; text-align: center; color: var(--text2); font-size: 0.85rem; }}
</style>
</head>
<body>
<div class="container">
  <h1>🚀 LLM Inference Benchmark Report</h1>
  <p class="subtitle">Generated: {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S UTC')} | {len(results)} run(s)</p>

  <div class="grid">
    <div class="stat">
      <div class="stat-value">{results[0].metrics.tokens_per_second:.1f}</div>
      <div class="stat-label">Avg Tokens/sec</div>
    </div>
    <div class="stat">
      <div class="stat-value">{results[0].metrics.time_to_first_token * 1000:.1f}</div>
      <div class="stat-label">TTFT (ms)</div>
    </div>
    <div class="stat">
      <div class="stat-value">{results[0].metrics.num_generated_tokens}</div>
      <div class="stat-label">Total Generated Tokens</div>
    </div>
    <div class="stat">
      <div class="stat-value">{results[0].metrics.memory_peak / (1024 * 1024):.1f}</div>
      <div class="stat-label">Peak Memory (MB)</div>
    </div>
  </div>

  <h2>📊 Summary</h2>
  {summary_table}

  {charts_html}

  <h2>📋 Detailed Results</h2>
  {details}
</div>
<footer>
  <p>LLM Inference Benchmark Suite v0.1.0</p>
</footer>
</div>
</body>
</html>"""
        return html

    def _build_summary_table(self, results: List[BenchmarkResult]) -> str:
        """Build the summary comparison HTML table."""
        if len(results) == 1:
            r = results[0]
            rows = [
                ("Model", f"<code>{r.backend_info.get('model', 'N/A')}</code>"),
                ("Backend", f"<code>{r.backend_info.get('backend', 'N/A')}</code>"),
                ("Device", f"<code>{r.backend_info.get('device', 'N/A')}</code>"),
                ("Batch Size", str(r.workload.batch_size)),
                ("Prompt Length", str(r.workload.prompt_length)),
                ("Generation Length", str(r.workload.gen_length)),
                ("Iterations", str(r.workload.num_iterations)),
            ]
            rows_html = "".join(
                f"<tr><td>{k}</td><td>{v}</td></tr>" for k, v in rows
            )
            return f"<table>{rows_html}</table>"

        # Multi-result comparison table
        header = (
            "<thead><tr>"
            "<th>Workload</th>"
            "<th>Tokens/s</th>"
            "<th>TTFT (ms)</th>"
            "<th>P50 (ms)</th>"
            "<th>P95 (ms)</th>"
            "<th>P99 (ms)</th>"
            "<th>Memory (MB)</th>"
            "</tr></thead>"
        )
        body_rows = []
        for r in results:
            w = r.workload
            name = w.name or f"BS{w.batch_size}/P{w.prompt_length}/G{w.gen_length}"
            body_rows.append(
                f"<tr>"
                f"<td>{name}</td>"
                f"<td>{r.metrics.tokens_per_second:.2f}</td>"
                f"<td>{r.metrics.time_to_first_token * 1000:.2f}</td>"
                f"<td>{r.metrics.latency_percentiles.get('50', 0) * 1000:.2f}</td>"
                f"<td>{r.metrics.latency_percentiles.get('95', 0) * 1000:.2f}</td>"
                f"<td>{r.metrics.latency_percentiles.get('99', 0) * 1000:.2f}</td>"
                f"<td>{r.metrics.memory_peak / (1024 * 1024):.1f}</td>"
                f"</tr>"
            )
        return f"<table>{header}<tbody>{''.join(body_rows)}</tbody></table>"

    def _build_details(self, results: List[BenchmarkResult]) -> str:
        """Build detailed sections for each run."""
        sections = []
        for i, r in enumerate(results):
            sections.append(f"<div class='card'>")
            sections.append(
                f"<h3>Run {i + 1}: {r.workload.name or str(r.workload)}</h3>"
            )

            # Latency percentiles
            if r.metrics.latency_percentiles:
                sections.append("<h4>Latency Percentiles</h4>")
                rows = "".join(
                    f"<tr><td>P{p}</td><td>{v * 1000:.2f} ms</td></tr>"
                    for p, v in sorted(r.metrics.latency_percentiles.items())
                )
                sections.append(f"<table>{rows}</table>")

            # System info
            if r.system_info:
                sections.append("<h4>System Resources</h4>")
                sys_rows = [
                    ("Avg CPU", f"{r.system_info.get('cpu_avg', 0):.1f}%"),
                    ("Peak CPU", f"{r.system_info.get('cpu_peak', 0):.1f}%"),
                    ("Avg Memory", f"{r.system_info.get('memory_avg_percent', 0):.1f}%"),
                    ("Peak Memory", f"{r.system_info.get('memory_peak_percent', 0):.1f}%"),
                ]
                rows = "".join(
                    f"<tr><td>{k}</td><td>{v}</td></tr>" for k, v in sys_rows
                )
                sections.append(f"<table>{rows}</table>")

            sections.append("</div>")

        return "\n".join(sections)

    def _generate_charts(self, results: List[BenchmarkResult]) -> str:
        """Generate matplotlib charts and return as base64-embedded HTML."""
        if not HAS_MATPLOTLIB:
            return ""

        chart_sections = []

        try:
            # Chart 1: Tokens per second comparison
            fig, ax = plt.subplots(figsize=(10, 5))
            fig.patch.set_facecolor("#1e293b")
            ax.set_facecolor("#1e293b")

            names = [
                r.workload.name or f"BS{r.workload.batch_size}"
                for r in results
            ]
            tps = [r.metrics.tokens_per_second for r in results]

            bars = ax.bar(names, tps, color="#3b82f6", width=0.6)
            ax.set_xlabel("Workload", color="#94a3b8", fontsize=12)
            ax.set_ylabel("Tokens per Second", color="#94a3b8", fontsize=12)
            ax.set_title("Throughput by Workload", color="#f1f5f9", fontsize=14)
            ax.tick_params(colors="#94a3b8")
            for spine in ax.spines.values():
                spine.set_color("#475569")

            # Add value labels on bars
            for bar, val in zip(bars, tps):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + max(tps) * 0.01,
                    f"{val:.1f}",
                    ha="center",
                    color="#f1f5f9",
                    fontsize=10,
                )

            plt.tight_layout()
            chart_sections.append(
                f"<div class='chart'><h3>Throughput Comparison</h3>"
                f"<img src='data:image/png;base64,{self._fig_to_base64(fig)}' "
                f"alt='Throughput Chart'></div>"
            )
            plt.close(fig)

            # Chart 2: Latency percentiles comparison
            fig, ax = plt.subplots(figsize=(10, 5))
            fig.patch.set_facecolor("#1e293b")
            ax.set_facecolor("#1e293b")

            percentiles = ["50", "90", "95", "99"]
            x = np.arange(len(percentiles))
            width = 0.8 / max(len(results), 1)
            colors = ["#3b82f6", "#22c55e", "#f97316", "#ef4444", "#a855f7"]

            for i, r in enumerate(results):
                vals = [
                    r.metrics.latency_percentiles.get(p, 0) * 1000
                    for p in percentiles
                ]
                offset = (i - len(results) / 2 + 0.5) * width
                bars = ax.bar(
                    x + offset,
                    vals,
                    width * 0.8,
                    label=r.workload.name or f"Run {i + 1}",
                    color=colors[i % len(colors)],
                )

            ax.set_xlabel("Percentile", color="#94a3b8", fontsize=12)
            ax.set_ylabel("Latency (ms)", color="#94a3b8", fontsize=12)
            ax.set_title("Latency Distribution", color="#f1f5f9", fontsize=14)
            ax.set_xticks(x)
            ax.set_xticklabels([f"P{p}" for p in percentiles], color="#94a3b8")
            ax.tick_params(colors="#94a3b8")
            ax.legend(facecolor="#1e293b", edgecolor="#475569", labelcolor="#f1f5f9")
            for spine in ax.spines.values():
                spine.set_color("#475569")

            plt.tight_layout()
            chart_sections.append(
                f"<div class='chart'><h3>Latency Percentiles</h3>"
                f"<img src='data:image/png;base64,{self._fig_to_base64(fig)}' "
                f"alt='Latency Chart'></div>"
            )
            plt.close(fig)

            return "\n".join(chart_sections)

        except Exception as e:
            logger.warning(f"Failed to generate charts: {e}")
            return f"<div class='warning'>Chart generation failed: {e}</div>"

    @staticmethod
    def _fig_to_base64(fig: Any) -> str:
        """Convert a matplotlib figure to a base64-encoded PNG string.

        Args:
            fig: A matplotlib figure object.

        Returns:
            Base64-encoded PNG data as a string.
        """
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
        buf.seek(0)
        return base64.b64encode(buf.read()).decode("utf-8")
