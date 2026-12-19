#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Redraw independent publication Figures 3 and 4 from saved results.

Legacy four-panel drawing helpers are retained below for audit comparison;
the command-line entry point only writes the two revised figures.
"""

from __future__ import annotations

import argparse
import os
import tempfile
import warnings
from dataclasses import replace
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".matplotlib_cache"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import nibabel as nib
from statsmodels.stats.multitest import multipletests
from matplotlib import colors as mcolors
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap
from nilearn import plotting

from plot_l2score_publication_corr_panels import build_panel_rows, fdr_stars, panel_norm
from make_paper_figure_panels import SURFACE_RESULT_DIR, signed_surface_maps, make_white_transparent
from plot_positive_negative_same_brain import crop_white_margin as crop_original_surface_margin
from plot_style import (
    AXIS_LABEL_SIZE,
    BLUE,
    FIGURE_WIDTH_IN,
    INK,
    LIGHT_BLUE,
    LIGHT_GRAY,
    NEUTRAL_GRAY,
    RED,
    TICK_SIZE,
    add_panel_heading as add_publication_heading,
    apply_publication_style,
    save_publication_figure,
    signed_t_colormap,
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
FIGURE2_DIR = FINAL_MAIN_DIR / "figure2"
OUTPUT_DIR = FIGURE2_DIR / "unified_subfigures"
TOP_CLUSTER_DIR = (
    PROJECT_ROOT
    / "correct_analysis"
    / "analysis"
    / "results"
    / "label_l2pro_relax"
    / "smooth"
    / "singlemodu-glm-4mm"
    / "L2"
    / "derived_exports"
    / "supplement_label_site_top3_run_beta_behavior_corr"
)

PANEL_TITLES = {
    "A": "Sentence-level PRPS associations",
    "B": "Participant-level prediction associations",
    "C": "Whole-brain PRPS modulation",
    "D": "Across-passage consistency in exploratory PRPS ROIs",
}
ROI_DISPLAY_NAMES = {
    "cluster04_Lingual_L": "Left lingual gyrus",
    "cluster03_Postcentral_L": "Left postcentral gyrus",
    "cluster10_Caudate_L_nearby3vox": "Left caudate",
}


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 10.5,
            "axes.titlesize": 11.5,
            "axes.titleweight": "normal",
            "axes.labelsize": 11.5,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 9,
            "axes.linewidth": 0.9,
            "xtick.major.width": 0.9,
            "ytick.major.width": 0.9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 600,
        }
    )


def save_figure(fig: plt.Figure, stem: str) -> tuple[Path, Path]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    png_path = OUTPUT_DIR / f"{stem}.png"
    pdf_path = OUTPUT_DIR / f"{stem}.pdf"
    options = {
        "bbox_inches": "tight",
        "pad_inches": 0.08,
        "facecolor": "white",
        "edgecolor": "none",
    }
    fig.savefig(png_path, dpi=600, **options)
    fig.savefig(pdf_path, **options)
    plt.close(fig)
    return png_path, pdf_path


def add_panel_heading(container, title: str, panel_label: str | None = None) -> None:
    """Center the title while keeping the panel label at the upper left."""

    container.text(
        0.5,
        0.975,
        title,
        ha="center",
        va="top",
        fontsize=13,
        fontweight="normal",
    )
    if panel_label:
        container.text(
            0.02,
            0.975,
            panel_label,
            ha="left",
            va="top",
            fontsize=13,
            fontweight="bold",
        )


def draw_corr_panel(ax: plt.Axes, rows) -> None:
    cmap = LinearSegmentedColormap.from_list(
        "figure2_corr_rdbu",
        ["#4F78AD", "#F3F2EF", "#AD5F5F"],
    )
    norm = panel_norm(rows)
    row_positions: list[float] = []
    group_positions: dict[str, float] = {}
    cursor = 0.0
    last_group = None
    for row in rows:
        if row.group != last_group:
            if last_group is not None:
                cursor += 0.62
            group_positions[row.group] = cursor
            cursor += 0.68
            last_group = row.group
        row_positions.append(cursor)
        cursor += 0.86

    ax.set_xlim(norm.vmin, norm.vmax)
    ax.set_ylim(cursor - 0.2, -0.65)
    ax.axvline(0, color="#666666", linewidth=0.9)
    ax.grid(axis="x", color="#DEE3E6", linewidth=0.75)
    ax.set_axisbelow(True)
    ax.set_xlabel("Pearson's r")
    ax.set_yticks(row_positions)
    ax.set_yticklabels([row.label for row in rows])
    ax.tick_params(axis="y", length=0, pad=4)
    ax.tick_params(axis="x", direction="out", length=3.5)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)

    transform = ax.get_yaxis_transform()
    for group_name, y in group_positions.items():
        ax.text(
            -0.47,
            y,
            group_name,
            transform=transform,
            ha="left",
            va="center",
            fontsize=10.5,
            fontweight="bold",
            clip_on=False,
        )

    for row, y in zip(rows, row_positions):
        ax.scatter(
            [row.r],
            [y],
            s=56,
            facecolors=[cmap(norm(row.r))],
            edgecolors="#222222",
            linewidths=0.6,
            zorder=3,
        )
        ax.text(
            1.05,
            y,
            f"{row.r:.2f}{fdr_stars(row.p_corrected)}",
            transform=transform,
            ha="left",
            va="center",
            fontsize=9.5,
            clip_on=False,
        )


def render_corr_container(container, rows, title: str, panel_label: str | None) -> None:
    # Correlation panels are taller than C/D in the composite. Place their
    # headings closer to the axes so the A/B header band has the same compact
    # visual height as the lower-row panels.
    container.text(
        0.5,
        0.952,
        title,
        ha="center",
        va="top",
        fontsize=13,
        fontweight="normal",
    )
    if panel_label:
        container.text(
            0.02,
            0.952,
            panel_label,
            ha="left",
            va="top",
            fontsize=13,
            fontweight="bold",
        )
    ax = container.subplots()
    draw_corr_panel(ax, rows)
    container.subplots_adjust(left=0.46, right=0.80, bottom=0.13, top=0.895)
    container.text(
        0.46,
        0.025,
        "* FDR < .05; ** FDR < .01; *** FDR < .001.",
        ha="left",
        va="bottom",
        fontsize=8.8,
    )


def crop_white_margin(image: np.ndarray, cutoff: float = 0.995, pad: int = 8) -> np.ndarray:
    rgb = image[..., :3]
    content = np.any(rgb < cutoff, axis=2)
    if image.shape[-1] == 4:
        content &= image[..., 3] > 0.01
    ys, xs = np.where(content)
    if not len(xs):
        return image
    y0 = max(int(ys.min()) - pad, 0)
    y1 = min(int(ys.max()) + pad + 1, image.shape[0])
    x0 = max(int(xs.min()) - pad, 0)
    x1 = min(int(xs.max()) + pad + 1, image.shape[1])
    return image[y0:y1, x0:x1]


def load_surface_panel() -> np.ndarray:
    source = FIGURE2_DIR / "positive_negative_signed_t_surface.png"
    if not source.exists():
        raise FileNotFoundError(source)
    return crop_white_margin(plt.imread(source))


def render_surface_container(
    container,
    surface_image: np.ndarray,
    title: str,
    panel_label: str | None,
) -> None:
    add_panel_heading(container, title, panel_label)
    ax = container.subplots()
    ax.imshow(surface_image, interpolation="lanczos")
    ax.axis("off")
    container.subplots_adjust(left=0.02, right=0.98, bottom=0.03, top=0.88)


def stable_seed(value: object) -> int:
    return sum((index + 1) * ord(char) for index, char in enumerate(str(value))) % (2**32)


def load_distribution_data() -> tuple[pd.DataFrame, list[str]]:
    values = pd.read_csv(TOP_CLUSTER_DIR / "top_cluster_run_beta_long.csv")
    roi_names = list(values["roi_name"].dropna().unique())
    ordered = [roi for roi in ROI_DISPLAY_NAMES if roi in roi_names]
    ordered.extend([roi for roi in roi_names if roi not in ordered])
    return values, ordered


def draw_distribution_axes(axes: np.ndarray, values: pd.DataFrame, ordered: list[str]) -> None:
    for index, (ax, roi_name) in enumerate(zip(axes, ordered)):
        subset = values.loc[values["roi_name"].eq(roi_name)].copy()
        run_values = [
            subset.loc[subset["run"].eq(run), "beta"].dropna().to_numpy()
            for run in range(1, 6)
        ]
        rng = np.random.default_rng(stable_seed(roi_name))
        for run, run_data in enumerate(run_values, start=1):
            if not len(run_data):
                continue
            jitter = rng.uniform(-0.13, 0.13, size=len(run_data))
            ax.scatter(
                np.full(len(run_data), run, dtype=float) + jitter,
                run_data,
                s=12,
                color="#0F8F83",
                alpha=0.58,
                edgecolor="white",
                linewidth=0.25,
                zorder=1,
            )
        box = ax.boxplot(
            run_values,
            positions=np.arange(1, 6),
            widths=0.55,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "#D77A25", "linewidth": 1.2},
            whiskerprops={"color": "#3F3F3F", "linewidth": 0.9},
            capprops={"color": "#3F3F3F", "linewidth": 0.9},
            boxprops={"edgecolor": "#3F3F3F", "linewidth": 0.9},
        )
        for patch in box["boxes"]:
            patch.set_facecolor("#F3F6F5")
            patch.set_alpha(0.82)
        means = [np.nanmean(run_data) if len(run_data) else np.nan for run_data in run_values]
        ax.scatter(range(1, 6), means, color="#111111", marker="D", s=22, zorder=3)
        ax.axhline(0, color="#666666", linewidth=0.8, linestyle="--", zorder=0)
        ax.set_title(ROI_DISPLAY_NAMES.get(roi_name, roi_name), pad=5)
        ax.set_xticks(range(1, 6))
        ax.set_xticklabels([f"P{run}" for run in range(1, 6)])
        ax.set_xlabel("Passage")
        ax.set_ylabel("Contrast estimate (β)" if index == 0 else "")
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        ax.tick_params(direction="out", length=3)


def render_distribution_container(
    container,
    values: pd.DataFrame,
    ordered: list[str],
    title: str,
    panel_label: str | None,
) -> None:
    add_panel_heading(container, title, panel_label)
    axes = np.asarray(container.subplots(1, len(ordered), squeeze=False)[0], dtype=object)
    draw_distribution_axes(axes, values, ordered)
    container.subplots_adjust(left=0.10, right=0.985, bottom=0.20, top=0.80, wspace=0.40)


def make_standalone_panels(sentence_rows, participant_rows, surface_image, values, ordered):
    outputs: list[tuple[Path, Path]] = []

    fig_a = plt.figure(figsize=(5.5, 6.2))
    render_corr_container(fig_a, sentence_rows, PANEL_TITLES["A"], None)
    outputs.append(save_figure(fig_a, "A_sentence_level_PRPS_associations_unified"))

    fig_b = plt.figure(figsize=(5.5, 6.2))
    render_corr_container(fig_b, participant_rows, PANEL_TITLES["B"], None)
    outputs.append(save_figure(fig_b, "B_participant_level_PRPS_associations_unified"))

    fig_c = plt.figure(figsize=(5.5, 3.5))
    render_surface_container(fig_c, surface_image, PANEL_TITLES["C"], None)
    outputs.append(save_figure(fig_c, "C_whole_brain_PRPS_modulation_unified"))

    fig_d = plt.figure(figsize=(5.5, 3.5))
    render_distribution_container(fig_d, values, ordered, PANEL_TITLES["D"], None)
    outputs.append(save_figure(fig_d, "D_across_passage_consistency_exploratory_PRPS_ROIs_unified"))
    return outputs


def make_composite(sentence_rows, participant_rows, surface_image, values, ordered):
    fig = plt.figure(figsize=(11.2, 10.2), facecolor="white")
    subfigures = fig.subfigures(
        2,
        2,
        height_ratios=[1.65, 1.0],
        wspace=0.035,
        hspace=0.055,
        squeeze=False,
    )
    render_corr_container(subfigures[0, 0], sentence_rows, PANEL_TITLES["A"], "A")
    render_corr_container(subfigures[0, 1], participant_rows, PANEL_TITLES["B"], "B")
    render_surface_container(subfigures[1, 0], surface_image, PANEL_TITLES["C"], "C")
    render_distribution_container(
        subfigures[1, 1],
        values,
        ordered,
        PANEL_TITLES["D"],
        "D",
    )
    return save_figure(fig, "ABCD_two_row_composite_unified")


# Publication revision: redraw the two independent figures from saved analysis
# results.  The legacy four-panel exports above are retained for comparison.
REVISION_DIR = FIGURE2_DIR / "publication_revision"
PPVT_RAW_BEHAVIOR_DIR = FINAL_MAIN_DIR / "ppvt_raw_revision" / "behavior"
CORRELATION_XLIM = (-0.6, 0.6)
CORRELATION_TICKS = (-0.6, -0.3, 0.0, 0.3, 0.6)
FIGURE3B_FDR_FAMILIES = {
    "Language history": ("L2 Immersion", "L2 Dominance"),
    "Cognitive measures": (
        "Alerting network efficiency",
        "Orienting network efficiency",
        "Executive-control efficiency",
        "Verbal working memory",
        "Reading comprehension",
        "Receptive English vocabulary",
        "Nonverbal abstract reasoning",
        "Planning efficiency",
    ),
}


def figure3b_target_fdr(rows):
    """Adjust saved PRPS-pair p values within the two stated study aims.

    The source matrices and their full-matrix q values remain unchanged. Only
    the ten Figure 3B PRPS associations are in these two figure-level families.
    """
    if len(rows) != 10:
        raise ValueError(f"Expected 10 Figure 3B associations; found {len(rows)}")
    adjusted = {}
    for group, labels in FIGURE3B_FDR_FAMILIES.items():
        family_rows = [row for row in rows if row.group == group]
        if {row.label for row in family_rows} != set(labels) or len(family_rows) != len(labels):
            raise ValueError(f"Unexpected Figure 3B {group} variables")
        p_values = np.array([row.p_uncorrected for row in family_rows], dtype=float)
        if not np.isfinite(p_values).all():
            raise ValueError(f"Missing Figure 3B {group} p value")
        q_values = multipletests(p_values, method="fdr_bh")[1]
        adjusted.update({(group, row.label): float(q)
                         for row, q in zip(family_rows, q_values)})
    return [replace(row, p_corrected=adjusted[(row.group, row.label)]) for row in rows]


def save_figure3b_fdr_table(rows) -> Path:
    """Export the exact figure-level q values alongside their source p values."""
    REVISION_DIR.mkdir(parents=True, exist_ok=True)
    path = REVISION_DIR / "Figure3B_PRPS_target_FDR.csv"
    pd.DataFrame([
        {
            "family": row.group,
            "family_size": len(FIGURE3B_FDR_FAMILIES[row.group]),
            "measure": row.label,
            "pearson_r": row.r,
            "p_uncorrected": row.p_uncorrected,
            "q_bh_within_family": row.p_corrected,
        }
        for row in rows
    ]).to_csv(path, index=False, encoding="utf-8-sig")
    return path


def revision_correlation_marker(row) -> str:
    """Show FDR q < .05/.01 or uncorrected-only p < .05, using saved p values."""
    if np.isfinite(row.p_corrected) and row.p_corrected < 0.01:
        return "**"
    if np.isfinite(row.p_corrected) and row.p_corrected < 0.05:
        return "*"
    if np.isfinite(row.p_uncorrected) and row.p_uncorrected < 0.05:
        return "†"
    return ""


def draw_revision_correlation(ax: plt.Axes, rows, *, sentence: bool) -> None:
    """Draw saved Pearson coefficients and significance marks without recomputation."""
    expected = 9 if sentence else 10
    if len(rows) != expected:
        raise ValueError(f"Expected {expected} correlation rows; found {len(rows)}")
    if sentence:
        positions = np.linspace(1.2, 11.0, 9)
        groups = [("Sentence characteristics", 0.0)]
    else:
        positions = np.r_[1.2, 2.25, np.linspace(4.0, 11.0, 8)]
        groups = [("Language history", 0.0), ("Cognitive measures", 3.13)]

    ax.set_xlim(*CORRELATION_XLIM)
    ax.set_xticks(CORRELATION_TICKS)
    ax.set_ylim(11.7, -0.65)
    ax.set_yticks([])
    ax.set_xlabel("Pearson's r", fontsize=AXIS_LABEL_SIZE, labelpad=6)
    style_plot_axis(ax, grid_axis="x")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.axvline(0, color=NEUTRAL_GRAY, linewidth=0.9, zorder=1)
    transform = ax.get_yaxis_transform()
    for group, y in groups:
        ax.text(-1.53, y, group, transform=transform, ha="left", va="center",
                fontsize=9.2, fontweight="bold", color=INK, clip_on=False)
    for row, y in zip(rows, positions):
        display_label = row.label.replace("Executive-control", "Executive control")
        ax.text(-0.08, y, display_label, transform=transform, ha="right", va="center",
                fontsize=TICK_SIZE, color=INK, clip_on=False)
        ax.scatter(row.r, y, s=64, facecolor=RED if row.r > 0 else BLUE,
                   edgecolor=INK, linewidth=0.45, zorder=3)
        ax.text(1.07, y, f"{row.r:.2f}{revision_correlation_marker(row)}",
                transform=transform, ha="left", va="center", fontsize=TICK_SIZE,
                color=INK, clip_on=False)


def make_figure3(sentence_rows, participant_rows) -> list[Path]:
    participant_rows = figure3b_target_fdr(participant_rows)
    save_figure3b_fdr_table(participant_rows)
    # Sort by the magnitude of the saved Pearson r values. Keep the two
    # participant-level categories separate so their headings remain accurate.
    sentence_rows = sorted(sentence_rows, key=lambda row: abs(row.r), reverse=True)
    participant_rows = [
        row
        for group in ("Language history", "Cognitive measures")
        for row in sorted(
            (row for row in participant_rows if row.group == group),
            key=lambda row: abs(row.r),
            reverse=True,
        )
    ]
    fig = plt.figure(figsize=(FIGURE_WIDTH_IN, 5.05), facecolor="white")
    add_publication_heading(fig, "A", PANEL_TITLES["A"], left=0.008, center=0.27, y=0.965)
    add_publication_heading(fig, "B", PANEL_TITLES["B"], left=0.508, center=0.75, y=0.965)
    ax_a = fig.add_axes([0.275, 0.15, 0.153, 0.735])
    ax_b = fig.add_axes([0.755, 0.15, 0.153, 0.735])
    draw_revision_correlation(ax_a, sentence_rows, sentence=True)
    draw_revision_correlation(ax_b, participant_rows, sentence=False)
    return save_publication_figure(fig, REVISION_DIR, "Figure3_correlations")


def render_original_signed_t_views():
    """Use the original thresholded NIfTIs, projection, views and colour range."""
    positive = nib.load(SURFACE_RESULT_DIR / "spmT_0001_voxel_0p001_unc_thresholded.nii.gz")
    negative = nib.load(SURFACE_RESULT_DIR / "spmT_0002_voxel_0p001_unc_thresholded.nii.gz")
    fsaverage, maps, vmax = signed_surface_maps(positive, negative)
    cmap = signed_t_colormap()
    mesh = {"left": fsaverage.pial_left, "right": fsaverage.pial_right}
    sulc = {"left": fsaverage.sulc_left, "right": fsaverage.sulc_right}
    views = {}
    with tempfile.TemporaryDirectory() as temporary, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for index, (hemi, view) in enumerate(
            (("left", "lateral"), ("left", "medial"),
             ("right", "lateral"), ("right", "medial"))
        ):
            target = Path(temporary) / f"view_{index}.png"
            plotting.plot_surf_stat_map(
                surf_mesh=mesh[hemi], stat_map=maps[hemi], bg_map=sulc[hemi],
                hemi=hemi, view=view, threshold=1e-12, cmap=cmap,
                colorbar=False, symmetric_cbar=True, vmin=-vmax, vmax=vmax,
                alpha=1.0, bg_on_data=False, title="", output_file=str(target),
            )
            views[(hemi, view)] = make_white_transparent(
                crop_original_surface_margin(plt.imread(target), pad=8)
            )
    return views, vmax, cmap


def draw_revision_roi(ax: plt.Axes, values: pd.DataFrame, roi_name: str) -> None:
    subset = values.loc[values["roi_name"].eq(roi_name)]
    runs = [subset.loc[subset["run"].eq(run), "beta"].dropna().to_numpy()
            for run in range(1, 6)]
    if not all(len(run) for run in runs):
        raise ValueError(f"Missing passage beta values for {roi_name}")
    box = ax.boxplot(
        runs, positions=np.arange(1, 6), widths=0.53, patch_artist=True,
        showfliers=False,
        medianprops={"color": INK, "linewidth": 0.95},
        whiskerprops={"color": NEUTRAL_GRAY, "linewidth": 0.75},
        capprops={"color": NEUTRAL_GRAY, "linewidth": 0.75},
        boxprops={"edgecolor": NEUTRAL_GRAY, "linewidth": 0.75},
    )
    for patch in box["boxes"]:
        patch.set_facecolor(LIGHT_BLUE)
        patch.set_alpha(0.40)
    rng = np.random.default_rng(stable_seed(roi_name))
    for passage, data in enumerate(runs, start=1):
        jitter = rng.uniform(-0.13, 0.13, size=len(data))
        ax.scatter(np.full(len(data), passage) + jitter, data, s=15,
                   color=RED, alpha=0.52, edgecolors="none", zorder=3)
    ax.scatter(range(1, 6), [np.mean(data) for data in runs],
               color=INK, marker="D", s=19, zorder=4)
    ax.axhline(0, color=NEUTRAL_GRAY, linewidth=0.8, linestyle="--", zorder=0)
    ax.set_xlim(0.55, 5.45)
    all_beta = np.concatenate(runs)
    spread = max(float(np.ptp(all_beta)), 0.1)
    ax.set_ylim(float(np.min(all_beta) - 0.055 * spread),
                float(np.max(all_beta) + 0.055 * spread))
    ax.set_title(ROI_DISPLAY_NAMES[roi_name], fontsize=10.8, fontweight="bold", pad=8)
    ax.set_xticks(range(1, 6), [f"P{run}" for run in range(1, 6)])
    ax.set_xlabel("Passage", fontsize=AXIS_LABEL_SIZE)
    ax.set_ylabel("Contrast estimate (β)", fontsize=AXIS_LABEL_SIZE)
    style_plot_axis(ax, grid_axis="y")


def make_figure4(values: pd.DataFrame, ordered: list[str]) -> list[Path]:
    if ordered != list(ROI_DISPLAY_NAMES):
        raise ValueError(f"Unexpected ROI set/order: {ordered}")
    views, vmax, cmap = render_original_signed_t_views()
    fig = plt.figure(figsize=(FIGURE_WIDTH_IN, 7.55), facecolor="white")
    add_publication_heading(fig, "A", "Whole-brain PRPS modulation",
                            left=0.008, center=0.5, y=0.978)
    # Preserve the original 2 x 2 orientation while giving each surface view
    # nearly half the available figure width.
    for (hemi, view), bounds in zip(
        (("left", "lateral"), ("left", "medial"),
         ("right", "lateral"), ("right", "medial")),
        ([0.055, 0.755, 0.405, 0.17], [0.465, 0.755, 0.405, 0.17],
         [0.055, 0.578, 0.405, 0.17], [0.465, 0.578, 0.405, 0.17]),
    ):
        ax = fig.add_axes(bounds)
        ax.imshow(views[(hemi, view)], interpolation="none")
        ax.axis("off")
    norm = mcolors.Normalize(vmin=-vmax, vmax=vmax)
    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    color_ax = fig.add_axes([0.905, 0.605, 0.018, 0.28])
    bar = fig.colorbar(sm, cax=color_ax)
    bar.set_label("Signed T", fontsize=AXIS_LABEL_SIZE)
    bar.set_ticks([-vmax, -vmax / 2, 0, vmax / 2, vmax])
    bar.set_ticklabels([f"{-vmax:.1f}", f"{-vmax / 2:.1f}", "0",
                        f"{vmax / 2:.1f}", f"{vmax:.1f}"])
    bar.ax.tick_params(labelsize=TICK_SIZE)
    add_publication_heading(fig, "B", "Across-passage consistency in exploratory PRPS ROIs",
                            left=0.008, center=0.5, y=0.525)
    for roi, left in zip(ordered, (0.075, 0.395, 0.715)):
        draw_revision_roi(fig.add_axes([left, 0.12, 0.235, 0.345]), values, roi)
    return save_publication_figure(fig, REVISION_DIR, "Figure4_fMRI_ROI")


def main(*, figure3_only: bool = False) -> None:
    apply_publication_style()
    sentence_rows, participant_rows = build_panel_rows(
        FINAL_MAIN_DIR / "sentence",
        FINAL_MAIN_DIR / "behavior",
        cognitive_behavior_dir=PPVT_RAW_BEHAVIOR_DIR,
    )
    # Figure 2 focuses panel A on sentence characteristics and panel B on
    # participant correlates other than the defining L2-proficiency measure.
    sentence_rows = [
        row for row in sentence_rows if row.group != "Eye-movement measures"
    ]
    participant_rows = [
        row for row in participant_rows if row.label != "L2 Proficiency"
    ]
    outputs = make_figure3(sentence_rows, participant_rows)
    if not figure3_only:
        values, ordered = load_distribution_data()
        outputs.extend(make_figure4(values, ordered))
    for path in outputs:
        print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure3-only", action="store_true",
                        help="Export only Figure 3 and its PRPS-target FDR table")
    main(figure3_only=parser.parse_args().figure3_only)
