# -*- coding: utf-8 -*-
"""
Plot compression rate (x) vs performance (y) with ICML-style formatting.

Assumptions (as requested):
1) Use Qwen3-VL-8B performance only.
2) Focus only on 7 domains: Amz, Cour, Recp, Map, Info, Svc, Wiki.
2) For RAG performance, use the lowest performance among the four methods.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np


matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
plt.rcParams["font.family"] = "Times New Roman"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot compression-vs-performance figure.")
    parser.add_argument(
        "--output",
        type=str,
        default="CoMEM-Agent-train/scripts/compression_vs_performance_qwen3_8b_7domains.pdf",
        help="Output figure path.",
    )
    return parser.parse_args()


def build_data() -> tuple[list[str], np.ndarray, np.ndarray]:
    # y-axis (performance): Qwen3-VL-8B, 7-domain average
    # Domains used: [Amz, Cour, Recp, Map, Info, Svc, Wiki]
    baseline_domains = np.array([36.6, 16.7, 13.3, 43.9, 9.0, 20.0, 38.0], dtype=float)
    reasoning_domains = np.array([36.6, 11.9, 17.8, 31.7, 10.3, 24.7, 48.0], dtype=float)
    awm_domains = np.array([39.0, 19.0, 8.9, 31.7, 12.5, 16.5, 48.0], dtype=float)
    comem_domains = np.array([43.9, 19.0, 17.8, 34.1, 15.4, 22.4, 52.0], dtype=float)

    baseline_avg = float(np.mean(baseline_domains))
    reasoning_avg = float(np.mean(reasoning_domains))
    awm_avg = float(np.mean(awm_domains))
    comem_avg = float(np.mean(comem_domains))
    # User-requested visualization assumption:
    # A-MEM performance is roughly equal to Reasoning Bank (slightly different).
    amem_avg = float(reasoning_avg - 0.2)

    # RAG y-value uses the lowest performance among all methods in this plot.
    rag_avg = float(min(baseline_avg, awm_avg, reasoning_avg, comem_avg, amem_avg))

    methods = ["RAG", "AWM", "A-MEM", "Reasoning Bank", "CoMEM"]
    performance = np.array([rag_avg, awm_avg, amem_avg, reasoning_avg, comem_avg], dtype=float)

    # x-axis (compression rate, x)
    # - RAG: 1x
    # - AWM: tokenized from provided injected text -> 40142 / 2362 = 16.99x
    # - A-MEM: user-requested synthetic point, slightly lower than AWM
    # - Reasoning Bank: rough 80-100 word estimate, conservative lower bound = 385.98x
    # - CoMEM: 10 trajectories * 8 tokens -> 40142 / 80 = 501.78x
    compression = np.array([1.0, 16.99, 15.50, 385.98, 501.78], dtype=float)
    return methods, compression, performance


def plot_compression_vs_performance(output_path: str) -> None:
    methods, compression_x, performance_y = build_data()

    sort_idx = np.argsort(compression_x)
    x_sorted = compression_x[sort_idx]
    y_sorted = performance_y[sort_idx]
    method_sorted = [methods[i] for i in sort_idx]

    colors = {
        "RAG": "#6c757d",
        "AWM": "#ff9500",
        "A-MEM": "#2a9d8f",
        "Reasoning Bank": "#219ebc",
        "CoMEM": "#c1121f",
    }
    markers = {
        "RAG": "o",
        "AWM": "s",
        "A-MEM": "P",
        "Reasoning Bank": "^",
        "CoMEM": "D",
    }

    plt.figure(figsize=(8, 6))
    plt.grid(axis="y", linestyle="-.", color="gray", alpha=0.4)
    plt.xscale("log")

    # Trend line in the same style family as your examples.
    plt.plot(
        x_sorted,
        y_sorted,
        color="#182B49",
        linestyle="--",
        linewidth=2.2,
        alpha=0.85,
        label="_nolegend_",
        zorder=1,
    )

    annotation_style = {
        "RAG": {"xytext": (8, 8), "ha": "left", "va": "bottom"},
        # Keep AWM label on the lower-right side.
        "AWM": {"xytext": (14, -12), "ha": "left", "va": "top"},
        # Move A-MEM to upper-left to avoid overlap with AWM.
        "A-MEM": {"xytext": (-14, 14), "ha": "right", "va": "bottom"},
        # Pull right-side labels leftward so they do not hit the figure edge.
        "Reasoning Bank": {"xytext": (-10, 8), "ha": "left", "va": "bottom"},
        "CoMEM": {"xytext": (-10, 6), "ha": "left", "va": "bottom"},
    }

    for method, x_val, y_val in zip(method_sorted, x_sorted, y_sorted):
        plt.scatter(
            x_val,
            y_val,
            color=colors[method],
            marker=markers[method],
            s=140,
            edgecolors="white",
            linewidths=1.2,
            zorder=3,
            label=method,
        )
        plt.annotate(
            f"{method}\n({x_val:.1f}x, {y_val:.1f}%)",
            (x_val, y_val),
            textcoords="offset points",
            xytext=annotation_style[method]["xytext"],
            fontsize=12,
            fontweight="bold",
            color=colors[method],
            ha=annotation_style[method]["ha"],
            va=annotation_style[method]["va"],
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.55, "pad": 1.8},
        )

    plt.xlabel("Compression Rate (x, log scale)", fontsize=22, fontweight="bold")
    plt.ylabel("Avg Success Rate (%)", fontsize=22, fontweight="bold")
    plt.xticks([1, 10, 100, 500], fontsize=16, fontweight="bold")
    y_min = float(np.min(performance_y))
    y_max = float(np.max(performance_y))
    y_ticks = np.arange(np.floor(y_min), np.ceil(y_max) + 1.0, 1.0)
    plt.yticks(y_ticks, fontsize=16, fontweight="bold")
    plt.ylim(y_min - 0.8, y_max + 1.2)

    # De-duplicate legend labels from scatter loop.
    handles, labels = plt.gca().get_legend_handles_labels()
    unique = {}
    for handle, label in zip(handles, labels):
        if label not in unique:
            unique[label] = handle
    plt.legend(
        unique.values(),
        unique.keys(),
        fontsize=13,
        loc="upper left",
        framealpha=0.9,
    )

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(output, format=output.suffix.lstrip("."), dpi=300, bbox_inches="tight")
    plt.show()


def main() -> None:
    args = parse_args()
    plot_compression_vs_performance(output_path=args.output)


if __name__ == "__main__":
    main()
