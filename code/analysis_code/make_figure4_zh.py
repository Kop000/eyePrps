#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Generate the Chinese manuscript Figure 4 as PNG and editable SVG only."""

from __future__ import annotations

import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".matplotlib_cache"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import colors as mcolors
from matplotlib.cm import ScalarMappable
import numpy as np

from make_unified_figure2_subplots import (
    ROI_DISPLAY_NAMES,
    load_distribution_data,
    render_original_signed_t_views,
    stable_seed,
)
from plot_style import (
    AXIS_LABEL_SIZE,
    FIGURE_WIDTH_IN,
    INK,
    LIGHT_BLUE,
    NEUTRAL_GRAY,
    RED,
    TICK_SIZE,
    apply_publication_style,
    style_plot_axis,
)


FINAL_MAIN_DIR = (
    PROJECT_ROOT
    / "correct_analysis"
    / "analysis"
    / "results"
    / "label_l2pro_relax"
    / "l2score_final_main"
)
ROI_LABELS_ZH = {
    "cluster04_Lingual_L": "左侧舌回",
    "cluster03_Postcentral_L": "左侧中央后回",
    "cluster10_Caudate_L_nearby3vox": "左侧尾状核",
}


def apply_chinese_style() -> None:
    apply_publication_style()
    plt.rcParams.update(
        {
            "font.family": ["Microsoft YaHei", "SimHei", "Arial"],
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def add_heading(fig: plt.Figure, label: str, title: str, *, y: float) -> None:
    fig.text(0.008, y, label, fontsize=11.5, fontweight="bold", ha="left", va="top")
    fig.text(0.5, y, title, fontsize=11.0, fontweight="bold", ha="center", va="top")


def draw_roi_zh(ax: plt.Axes, values, roi_name: str) -> None:
    subset = values.loc[values["roi_name"].eq(roi_name)]
    passages = [
        subset.loc[subset["run"].eq(run), "beta"].dropna().to_numpy()
        for run in range(1, 6)
    ]
    if not all(len(data) for data in passages):
        raise ValueError(f"Missing passage beta values for {roi_name}")

    boxes = ax.boxplot(
        passages,
        positions=np.arange(1, 6),
        widths=0.53,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": INK, "linewidth": 0.95},
        whiskerprops={"color": NEUTRAL_GRAY, "linewidth": 0.75},
        capprops={"color": NEUTRAL_GRAY, "linewidth": 0.75},
        boxprops={"edgecolor": NEUTRAL_GRAY, "linewidth": 0.75},
    )
    for patch in boxes["boxes"]:
        patch.set_facecolor(LIGHT_BLUE)
        patch.set_alpha(0.40)

    rng = np.random.default_rng(stable_seed(roi_name))
    for passage, data in enumerate(passages, start=1):
        jitter = rng.uniform(-0.13, 0.13, size=len(data))
        ax.scatter(
            np.full(len(data), passage) + jitter,
            data,
            s=15,
            color=RED,
            alpha=0.52,
            edgecolors="none",
            zorder=3,
        )
    ax.scatter(
        range(1, 6),
        [np.mean(data) for data in passages],
        color=INK,
        marker="D",
        s=19,
        zorder=4,
    )
    ax.axhline(0, color=NEUTRAL_GRAY, linewidth=0.8, linestyle="--", zorder=0)
    ax.set_xlim(0.55, 5.45)
    all_beta = np.concatenate(passages)
    spread = max(float(np.ptp(all_beta)), 0.1)
    ax.set_ylim(float(np.min(all_beta) - 0.055 * spread), float(np.max(all_beta) + 0.055 * spread))
    ax.set_title(ROI_LABELS_ZH[roi_name], fontsize=10.8, fontweight="bold", pad=8)
    ax.set_xticks(range(1, 6), [str(run) for run in range(1, 6)])
    ax.set_xlabel("篇章", fontsize=AXIS_LABEL_SIZE)
    ax.set_ylabel("对比估计值（β）", fontsize=AXIS_LABEL_SIZE)
    style_plot_axis(ax, grid_axis="y")


def main() -> None:
    apply_chinese_style()
    values, ordered = load_distribution_data()
    if ordered != list(ROI_DISPLAY_NAMES):
        raise ValueError(f"Unexpected ROI set/order: {ordered}")
    views, vmax, cmap = render_original_signed_t_views()

    fig = plt.figure(figsize=(FIGURE_WIDTH_IN, 7.55), facecolor="white")
    add_heading(fig, "A", "全脑 PRPS 调制", y=0.978)
    for (hemi, view), bounds in zip(
        (("left", "lateral"), ("left", "medial"), ("right", "lateral"), ("right", "medial")),
        (
            [0.055, 0.755, 0.405, 0.17],
            [0.465, 0.755, 0.405, 0.17],
            [0.055, 0.578, 0.405, 0.17],
            [0.465, 0.578, 0.405, 0.17],
        ),
    ):
        ax = fig.add_axes(bounds)
        ax.imshow(views[(hemi, view)], interpolation="none")
        ax.axis("off")

    norm = mcolors.Normalize(vmin=-vmax, vmax=vmax)
    scalar_map = ScalarMappable(norm=norm, cmap=cmap)
    scalar_map.set_array([])
    color_ax = fig.add_axes([0.905, 0.605, 0.018, 0.28])
    colorbar = fig.colorbar(scalar_map, cax=color_ax)
    colorbar.set_label("带符号 T 值", fontsize=AXIS_LABEL_SIZE)
    colorbar.set_ticks([-vmax, -vmax / 2, 0, vmax / 2, vmax])
    colorbar.set_ticklabels(
        [f"{-vmax:.1f}", f"{-vmax / 2:.1f}", "0", f"{vmax / 2:.1f}", f"{vmax:.1f}"]
    )
    colorbar.ax.tick_params(labelsize=TICK_SIZE)

    add_heading(fig, "B", "探索性 PRPS ROI 的跨篇章一致性", y=0.525)
    for roi, left in zip(ordered, (0.075, 0.395, 0.715)):
        draw_roi_zh(fig.add_axes([left, 0.12, 0.235, 0.345]), values, roi)

    outputs = []
    for suffix in ("svg", "png"):
        path = FINAL_MAIN_DIR / f"Figure4_fMRI_ROI_zh.{suffix}"
        kwargs = {"dpi": 600} if suffix == "png" else {}
        fig.savefig(path, facecolor="white", edgecolor="none", **kwargs)
        outputs.append(path)
    plt.close(fig)
    for path in outputs:
        print(path)


if __name__ == "__main__":
    main()
