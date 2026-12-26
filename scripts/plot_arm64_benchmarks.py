# -*- coding: utf-8 -*-
"""Plot Phase 4A ARM64 CellViT-SAM-H batch-size benchmarks.

Reads the CSV files in docs/data and writes SVG figures to docs/figures.
This script does not rerun whole-slide inference.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402,I001


REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "docs" / "data"
FIGURE_DIR = REPO_ROOT / "docs" / "figures"
WSI_CSV = DATA_DIR / "arm64_phase4a_wsi.csv"

# Colour-blind friendly palette
COLOR_WALL = "#0072B2"
COLOR_LOOP = "#E69F00"
COLOR_ALLOC = "#0072B2"
COLOR_RESERVED = "#D55E00"
COLOR_DROP = "#009E73"
COLOR_THROUGHPUT = "#0072B2"


def load_wsi_rows(path: Path) -> list[dict[str, str]]:
    """Load whole-slide benchmark rows from CSV."""
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _style_axes(ax: plt.Axes, xlabel: str, ylabel: str, title: str) -> None:
    """Apply a compact publication-style axis layout."""
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle=":", linewidth=0.6, alpha=0.7)
    ax.set_axisbelow(True)


def plot_runtime(rows: list[dict[str, str]], out_path: Path) -> None:
    """Plot wall-clock and patch/model loop runtime."""
    batches = [int(row["batch_size"]) for row in rows]
    wall = [float(row["wall_s"]) for row in rows]
    loop = [float(row["loop_s"]) for row in rows]
    x = list(range(len(batches)))
    width = 0.36

    fig, ax = plt.subplots(figsize=(6.4, 4.0), constrained_layout=True)
    ax.bar(
        [i - width / 2 for i in x],
        wall,
        width=width,
        color=COLOR_WALL,
        label="Wall-clock runtime",
    )
    ax.bar(
        [i + width / 2 for i in x],
        loop,
        width=width,
        color=COLOR_LOOP,
        label="Patch/model loop",
    )
    ax.set_xticks(x, [str(batch) for batch in batches])
    _style_axes(
        ax,
        "Inference batch size",
        "Runtime (s)",
        "SAM-H 40x runtime on JP2K-33003-2.svs",
    )
    ax.set_ylim(0, 850)
    ax.legend(frameon=False)
    fig.savefig(out_path, format="svg")
    plt.close(fig)


def plot_memory(rows: list[dict[str, str]], out_path: Path) -> None:
    """Plot allocated, reserved and available-memory decrease."""
    batches = [int(row["batch_size"]) for row in rows]
    alloc = [float(row["peak_alloc_gb"]) for row in rows]
    reserved = [float(row["peak_reserved_gb"]) for row in rows]
    drop = [float(row["avail_drop_gb"]) for row in rows]
    x = list(range(len(batches)))
    width = 0.25

    fig, ax = plt.subplots(figsize=(6.4, 4.0), constrained_layout=True)
    ax.bar(
        [i - width for i in x],
        alloc,
        width=width,
        color=COLOR_ALLOC,
        label="GPU memory allocated",
    )
    ax.bar(
        x,
        reserved,
        width=width,
        color=COLOR_RESERVED,
        label="GPU memory reserved",
    )
    ax.bar(
        [i + width for i in x],
        drop,
        width=width,
        color=COLOR_DROP,
        label="Available unified-memory decrease",
    )
    ax.set_xticks(x, [str(batch) for batch in batches])
    _style_axes(
        ax,
        "Inference batch size",
        "Memory (GB)",
        "SAM-H 40x memory use on NVIDIA GB10",
    )
    ax.set_ylim(0, 75)
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(out_path, format="svg")
    plt.close(fig)


def plot_throughput(rows: list[dict[str, str]], out_path: Path) -> None:
    """Plot whole-slide loop throughput."""
    batches = [int(row["batch_size"]) for row in rows]
    throughput = [float(row["loop_patches_per_s"]) for row in rows]

    fig, ax = plt.subplots(figsize=(6.4, 4.0), constrained_layout=True)
    ax.bar(
        [str(batch) for batch in batches],
        throughput,
        color=COLOR_THROUGHPUT,
        width=0.55,
    )
    _style_axes(
        ax,
        "Inference batch size",
        "Loop throughput (patches/s)",
        "SAM-H 40x patch/model loop throughput",
    )
    ax.set_ylim(0, 1.2)
    fig.savefig(out_path, format="svg")
    plt.close(fig)


def main() -> None:
    """Generate the three ARM64 benchmark figures."""
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    rows = load_wsi_rows(WSI_CSV)
    plot_runtime(rows, FIGURE_DIR / "arm64_runtime.svg")
    plot_memory(rows, FIGURE_DIR / "arm64_memory.svg")
    plot_throughput(rows, FIGURE_DIR / "arm64_throughput.svg")
    print(f"Wrote figures to {FIGURE_DIR}")


if __name__ == "__main__":
    main()
