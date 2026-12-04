"""
Plot accuracy-drop results from a CSV results file.

Generates:
  - Perplexity vs compression ratio scatter plot
  - Task accuracy bar chart (method comparison)
  - Calibration study line plots (PPL vs n_samples, source)
  - Tokens/sec vs compression ratio
  - Memory usage grouped bar chart

Usage:
    python scripts/plot_results.py --results results/results.csv --output reports/
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

logger = logging.getLogger(__name__)
plt.rcParams.update({
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
})


def load_results(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    return df


# ---------------------------------------------------------------------------
# Plot 1: Perplexity vs Compression Ratio
# ---------------------------------------------------------------------------

def plot_ppl_vs_compression(df: pd.DataFrame, out: Path):
    fig, ax = plt.subplots(figsize=(8, 5))
    methods = df["method"].unique()
    colors = plt.cm.tab10.colors

    for i, method in enumerate(methods):
        sub = df[df["method"] == method]
        ax.scatter(
            sub["compression_ratio"],
            sub["perplexity"],
            label=method,
            s=80,
            color=colors[i % len(colors)],
            zorder=5,
        )
        for _, row in sub.iterrows():
            ax.annotate(
                f"{row['bits']}b g{row['group_size']}",
                (row["compression_ratio"], row["perplexity"]),
                textcoords="offset points",
                xytext=(5, 3),
                fontsize=8,
            )

    ax.set_xlabel("Compression Ratio (×)")
    ax.set_ylabel("Perplexity (WikiText-2) ↓")
    ax.set_title("Perplexity vs Compression Ratio")
    ax.legend(title="Method", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    out_file = out / "ppl_vs_compression.png"
    fig.savefig(out_file, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", out_file)
    return out_file


# ---------------------------------------------------------------------------
# Plot 2: Task accuracy comparison
# ---------------------------------------------------------------------------

def plot_task_accuracy(df: pd.DataFrame, out: Path):
    task_cols = [c for c in df.columns if c.startswith("acc_")]
    if not task_cols:
        logger.warning("No task accuracy columns found. Skipping.")
        return

    methods = df["method"].tolist()
    x = np.arange(len(task_cols))
    width = 0.8 / len(methods)
    colors = plt.cm.tab10.colors

    fig, ax = plt.subplots(figsize=(10, 5))
    for i, (_, row) in enumerate(df.iterrows()):
        values = [row.get(tc, 0) for tc in task_cols]
        offset = (i - len(methods) / 2 + 0.5) * width
        ax.bar(x + offset, values, width, label=row["method"], color=colors[i % len(colors)])

    ax.set_xticks(x)
    ax.set_xticklabels([c.replace("acc_", "") for c in task_cols], rotation=20, ha="right")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
    ax.set_title("Zero-Shot Task Accuracy by Method")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    out_file = out / "task_accuracy.png"
    fig.savefig(out_file, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", out_file)
    return out_file


# ---------------------------------------------------------------------------
# Plot 3: Calibration study — PPL vs n_samples
# ---------------------------------------------------------------------------

def plot_calibration_study(df: pd.DataFrame, out: Path):
    if "n_calib_samples" not in df.columns or df["n_calib_samples"].nunique() < 2:
        logger.info("Not enough calibration variation for calibration study plot.")
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    for source in df["calib_source"].unique():
        sub = df[df["calib_source"] == source].groupby("n_calib_samples")["perplexity"].mean()
        ax.plot(sub.index, sub.values, marker="o", label=source)

    ax.set_xlabel("Calibration Samples")
    ax.set_ylabel("Perplexity (WikiText-2) ↓")
    ax.set_title("Effect of Calibration Set Size on Perplexity")
    ax.legend(title="Source")
    fig.tight_layout()
    out_file = out / "calibration_study.png"
    fig.savefig(out_file, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", out_file)
    return out_file


# ---------------------------------------------------------------------------
# Plot 4: Throughput vs Compression
# ---------------------------------------------------------------------------

def plot_speed_vs_compression(df: pd.DataFrame, out: Path):
    if "tokens_per_second" not in df.columns:
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    methods = df["method"].unique()
    colors = plt.cm.tab10.colors

    for i, method in enumerate(methods):
        sub = df[df["method"] == method].dropna(subset=["tokens_per_second", "compression_ratio"])
        ax.scatter(
            sub["compression_ratio"],
            sub["tokens_per_second"],
            label=method,
            s=80,
            color=colors[i % len(colors)],
        )

    ax.set_xlabel("Compression Ratio (×)")
    ax.set_ylabel("Throughput (tokens/s) ↑")
    ax.set_title("Inference Speed vs Compression Ratio")
    ax.legend(title="Method", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    out_file = out / "speed_vs_compression.png"
    fig.savefig(out_file, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", out_file)
    return out_file


# ---------------------------------------------------------------------------
# Plot 5: Memory usage
# ---------------------------------------------------------------------------

def plot_memory(df: pd.DataFrame, out: Path):
    if "peak_inference_mb" not in df.columns:
        return

    fig, ax = plt.subplots(figsize=(10, 5))
    labels = df["method"].tolist()
    x = np.arange(len(labels))
    width = 0.35

    ax.bar(x - width / 2, df["weight_memory_mb"] / 1024, width, label="Weight Memory (GB)")
    ax.bar(x + width / 2, df["peak_inference_mb"] / 1024, width, label="Peak Inference (GB)")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("GPU Memory (GB)")
    ax.set_title("GPU Memory Usage by Method")
    ax.legend()
    fig.tight_layout()
    out_file = out / "memory_usage.png"
    fig.savefig(out_file, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", out_file)
    return out_file


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    parser = argparse.ArgumentParser(description="Plot PTQ results")
    parser.add_argument("--results", required=True, help="Path to results CSV file.")
    parser.add_argument("--output", default="reports", help="Directory to save plots.")
    args = parser.parse_args()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_results(args.results)
    logger.info("Loaded %d rows from %s", len(df), args.results)

    plot_ppl_vs_compression(df, out_dir)
    plot_task_accuracy(df, out_dir)
    plot_calibration_study(df, out_dir)
    plot_speed_vs_compression(df, out_dir)
    plot_memory(df, out_dir)

    logger.info("All plots saved to %s", out_dir)


if __name__ == "__main__":
    main()

