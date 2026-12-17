"""Shared helpers for the benchmark scripts: metrics, tables, README updates."""

from __future__ import annotations

import os
import platform
import re
from pathlib import Path

from src.features import cap_truth, interval_coverage, nasa_score, rmse

ROOT = Path(__file__).resolve().parent.parent


def hardware() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            return f"GPU: {torch.cuda.get_device_name(0)}"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return f"Apple Silicon (MPS), {platform.machine()}"
    except ImportError:
        pass
    return f"CPU only: {platform.processor() or platform.machine()}, {os.cpu_count()} cores"


def score(y_true, pred) -> dict:
    """Metrics for one model. `pred` has columns mean, q10, q90."""
    capped = cap_truth(y_true)
    return {
        "rmse": round(rmse(y_true, pred["mean"]), 2),
        "rmse_capped": round(rmse(capped, pred["mean"]), 2),
        "nasa_score": round(nasa_score(y_true, pred["mean"]), 1),
        "coverage_10_90": round(interval_coverage(capped, pred["q10"], pred["q90"]), 2),
    }


def fmt_table(rows: list[dict], with_timing: bool) -> str:
    head = "| Model | Context rows | RMSE ↓ | RMSE, capped truth ↓ | NASA score ↓ | 10–90% coverage (target ≈ 0.80) |"
    sep = "|---|---|---|---|---|---|"
    if with_timing:
        head += " Fit s | Predict s |"
        sep += "---|---|"
    lines = [head, sep]
    for r in rows:
        line = (f"| {r['model']} | {r['context_rows']:,} | {r['rmse']:.1f} | {r['rmse_capped']:.1f} | "
                f"{r['nasa_score']:,.0f} | {r['coverage_10_90']:.2f} |")
        if with_timing:
            line += f" {r['fit_seconds']:.1f} | {r['predict_seconds']:.2f} |"
        lines.append(line)
    return "\n".join(lines)


def replace_readme_block(name: str, body: str) -> None:
    """Replace the text between <!-- {name}:start --> and <!-- {name}:end --> in README.md."""
    readme = ROOT / "README.md"
    text = readme.read_text()
    pattern = re.compile(rf"(<!-- {name}:start -->\n).*?(\n<!-- {name}:end -->)", re.S)
    if not pattern.search(text):
        raise SystemExit(f"README.md has no <!-- {name}:start --> / <!-- {name}:end --> markers")
    readme.write_text(pattern.sub(lambda m: m.group(1) + body + m.group(2), text))
