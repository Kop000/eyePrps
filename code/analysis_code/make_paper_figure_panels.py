#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Redraw Figure 1/2 manuscript panels with transparent publication styling."""

from __future__ import annotations

import tempfile
import warnings
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".matplotlib_cache"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from matplotlib import colors as mcolors
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from nilearn import datasets, plotting, surface
from sklearn.metrics import auc, roc_curve

from plot_l2score_publication_corr_panels import build_panel_rows, fdr_stars, panel_norm
from plot_positive_negative_same_brain import crop_white_margin, platform_path
PACKAGE_DIR = (
    PROJECT_ROOT
    / "correct_analysis"
    / "results"
    / "l2_pro_relax"
    / "no-attention84"
    / "main_model_final_package_20260810"
)
FINAL_MAIN_DIR = (
    PROJECT_ROOT
    / "correct_analysis"
    / "analysis"
    / "results"
    / "label_l2pro_relax"
    / "l2score_final_main"
)
FIGURE1_DIR = FINAL_MAIN_DIR / "figure1"
FIGURE2_DIR = FINAL_MAIN_DIR / "figure2"
SURFACE_RESULT_DIR = (
    PROJECT_ROOT
    / "correct_analysis"
    / "analysis"
    / "results"
    / "label_l2pro_relax"
    / "smooth"
    / "singlemodu-glm-4mm"
    / "L2"
    / "derived_exports"
    / "across_texts_single"
    / "clusterFWE005"
)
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

FEATURE_LABELS = {
    "TRIAL_FIXATION_COUNT": "Fixation count",
    "TRIAL_DWELL_TIME": "Fixation duration",
    "Count_Regress_Out": "Regression-out count",
    "Skip_Count": "Skip count",
}
ROI_DISPLAY_NAMES = {
    "cluster04_Lingual_L": "Left lingual gyrus",
    "cluster03_Postcentral_L": "Left postcentral gyrus",
    "cluster10_Caudate_L_nearby3vox": "Left caudate",
}
PASSAGE_LABELS = [f"Passage {i}" for i in range(1, 6)]


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 10.5,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9,
            "legend.title_fontsize": 9,
            "axes.linewidth": 0.9,
            "xtick.major.width": 0.9,
            "ytick.major.width": 0.9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.dpi": 600,
        }
    )


def save_panel(fig: plt.Figure, out_base: Path, *, png: bool = True) -> None:
    out_base.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".pdf", ".svg"):
        fig.savefig(
            platform_path(out_base.with_suffix(suffix)),
            bbox_inches="tight",
            pad_inches=0.08,
            transparent=True,
            facecolor="none",
            edgecolor="none",
        )
    if png:
        fig.savefig(
            platform_path(out_base.with_suffix(".png")),
            dpi=600,
            bbox_inches="tight",
            pad_inches=0.08,
            transparent=True,
            facecolor="none",
            edgecolor="none",
        )
    plt.close(fig)


def clean_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(color="#e6eaed", linewidth=0.8)
    ax.set_axisbelow(True)


def clear_axis_title(ax: plt.Axes) -> None:
    ax.set_title("")


def plot_prp_trajectory() -> None:
    summary = pd.read_csv(PACKAGE_DIR / "figures" / "prp_score_sentence_trajectory_summary.csv")
    text_order = (
        summary[["text_id", "text_name"]]
        .drop_duplicates()
        .sort_values("text_id")["text_name"]
        .tolist()
    )
    group_order = ["Lower proficiency", "Higher proficiency"]
    line_colors = {
        "Lower proficiency": "#2f5d7c",
        "Higher proficiency": "#9a5b52",
    }
    fill_colors = {
        "Lower proficiency": "#dce8f0",
        "Higher proficiency": "#eadbd8",
    }

    fig, axes = plt.subplots(2, 3, figsize=(10.2, 6.2), sharey=True)
    axes_flat = axes.ravel()
    for ax, text_name in zip(axes_flat, text_order):
        sub_text = summary.loc[summary["text_name"].eq(text_name)]
        for group in group_order:
            sub = sub_text.loc[sub_text["Group"].eq(group)].sort_values("sentence_id")
            x = sub["sentence_id"].to_numpy(dtype=float)
            y = sub["mean_prp_score"].to_numpy(dtype=float)
            sem = sub["sem_prp_score"].to_numpy(dtype=float)
            ax.fill_between(x, y - sem, y + sem, color=fill_colors[group], linewidth=0, zorder=1)
            ax.plot(x, y, color=line_colors[group], linewidth=2.2, label=group, zorder=2)
        clear_axis_title(ax)
        ax.set_xlabel("Sentence order")
        clean_axes(ax)
    for ax in axes_flat[len(text_order) :]:
        ax.axis("off")
    axes_flat[0].set_ylabel("PRP score")
    axes_flat[3].set_ylabel("PRP score")
    handles, labels = axes_flat[0].get_legend_handles_labels()
    axes_flat[-1].legend(handles, labels, loc="center", frameon=False)
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.09, top=0.96, wspace=0.20, hspace=0.30)
    save_panel(fig, FIGURE1_DIR / "prp_score_sentence_trajectory_by_text_group_publication")


def merge_fold_assignments(pred: pd.DataFrame) -> pd.DataFrame:
    fold_path = PACKAGE_DIR / "folds" / "sentence_sequence_repeated_5fold_assignments.csv"
    folds = pd.read_csv(fold_path)
    merge_cols = ["repeat", "seed", "participant_id"]
    merged = pred.merge(folds[merge_cols + ["fold"]], on=merge_cols, how="left", validate="one_to_one")
    if merged["fold"].isna().any():
        raise ValueError("Fold assignment merge failed.")
    merged["fold"] = merged["fold"].astype(int)
    return merged


def plot_main_model_roc_by_fold() -> None:
    pred = merge_fold_assignments(pd.read_csv(PACKAGE_DIR / "predictions" / "participant_oof_predictions_all_repeats.csv"))
    mean_fpr = np.linspace(0.0, 1.0, 201)
    tpr_stack: list[np.ndarray] = []
    auc_values: list[float] = []
    colors = ["#76a9cf", "#d9a46f", "#81b37a", "#c97b7b", "#9883bd"]

    fig, ax = plt.subplots(figsize=(5.4, 4.8))
    for idx, (fold, group) in enumerate(pred.groupby("fold", sort=True)):
        y_true = group["true_label"].astype(int).to_numpy()
        y_score = group["prob_class_1"].astype(float).to_numpy()
        fpr, tpr, _ = roc_curve(y_true, y_score)
        fold_auc = auc(fpr, tpr)
        interp_tpr = np.interp(mean_fpr, fpr, tpr)
        interp_tpr[0] = 0.0
        interp_tpr[-1] = 1.0
        tpr_stack.append(interp_tpr)
        auc_values.append(float(fold_auc))
        ax.step(
            fpr,
            tpr,
            where="post",
            linewidth=1.2,
            alpha=0.48,
            color=colors[idx % len(colors)],
            label=f"Fold {fold + 1} (AUC = {fold_auc:.2f})",
        )

    tprs = np.vstack(tpr_stack)
    mean_tpr = tprs.mean(axis=0)
    sd_tpr = tprs.std(axis=0, ddof=1)
    mean_auc = float(np.mean(auc_values))
    sd_auc = float(np.std(auc_values, ddof=1))
    ax.fill_between(
        mean_fpr,
        np.maximum(mean_tpr - sd_tpr, 0),
        np.minimum(mean_tpr + sd_tpr, 1),
        color="#b8c2cb",
        alpha=0.22,
        linewidth=0,
        label="±1 SD",
    )
    ax.plot([0, 1], [0, 1], linestyle="--", color="#777777", linewidth=1.4, label="Chance")
    ax.plot(mean_fpr, mean_tpr, color="#1f5a9d", linewidth=2.8, label=f"Mean ROC (AUC = {mean_auc:.2f} ± {sd_auc:.2f})")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    clear_axis_title(ax)
    ax.legend(loc="lower right", frameon=True, edgecolor="#d0d0d0", facecolor="white")
    clean_axes(ax)
    fig.tight_layout()
    save_panel(fig, FIGURE1_DIR / "main_model_roc_by_fold_publication")


def plot_feature_importance() -> None:
    summary = pd.read_csv(PACKAGE_DIR / "shap_from_artifact_run" / "sentence_sequence_feature_importance_summary.csv")
    tracking = summary.loc[~summary["feature"].astype(str).str.contains("_missing", case=False, regex=False)].copy()
    tracking["feature_label"] = tracking["feature"].map(FEATURE_LABELS).fillna(tracking["feature"])
    tracking = tracking.sort_values("importance_mean", ascending=True)

    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    ax.barh(
        tracking["feature_label"],
        tracking["importance_mean"],
        color="#5f93bd",
        edgecolor="#2f5d7c",
        linewidth=0.8,
    )
    ax.set_xlabel("Mean absolute SHAP value")
    clear_axis_title(ax)
    clean_axes(ax)
    ax.grid(axis="x", color="#e1e5e8", linewidth=0.8)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    save_panel(fig, FIGURE1_DIR / "sentence_sequence_feature_importance_publication")


def draw_corr_panel(ax: plt.Axes, rows, *, title: str, cmap, norm: Normalize) -> None:
    row_positions: list[float] = []
    group_positions: dict[str, float] = {}
    cursor = 0.0
    last_group = None
    for row in rows:
        if row.group != last_group:
            if last_group is not None:
                cursor += 0.62
            group_positions[row.group] = cursor
            cursor += 0.66
            last_group = row.group
        row_positions.append(cursor)
        cursor += 0.86

    ax.set_xlim(norm.vmin, norm.vmax)
    ax.set_ylim(cursor - 0.2, -0.65)
    ax.axvline(0, color="#6f6f6f", linewidth=0.9)
    ax.grid(axis="x", color="#dedede", linewidth=0.75)
    ax.set_xlabel("Pearson's r")
    clear_axis_title(ax)
    ax.set_yticks(row_positions)
    ax.set_yticklabels([row.label for row in rows])
    ax.tick_params(axis="y", length=0, pad=4)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)

    transform = ax.get_yaxis_transform()
    for group, y in group_positions.items():
        ax.text(-0.44, y, group, transform=transform, ha="left", va="center", fontweight="bold", clip_on=False)

    for row, y in zip(rows, row_positions):
        ax.scatter(
            [row.r],
            [y],
            s=58,
            facecolors=[cmap(norm(row.r))],
            edgecolors="#222222",
            linewidths=0.55,
            zorder=3,
        )
        ax.text(
            1.04,
            y,
            f"{row.r:.2f}{fdr_stars(row.p_corrected)}",
            transform=transform,
            ha="left",
            va="center",
            fontsize=9.2,
            clip_on=False,
        )


def save_corr_panel(rows, *, title: str, out_base: Path) -> None:
    cmap = LinearSegmentedColormap.from_list("paper_corr_rdbu", ["#4f78ad", "#f3f2ef", "#ad5f5f"])
    norm = panel_norm(rows)
    fig_height = max(4.8, 2.0 + 0.34 * len(rows))
    fig, ax = plt.subplots(figsize=(7.2, fig_height))
    draw_corr_panel(ax, rows, title=title, cmap=cmap, norm=norm)
    fig.subplots_adjust(left=0.44, right=0.80, bottom=0.14, top=0.91)
    fig.text(0.44, 0.035, "* FDR < .05; ** FDR < .01; *** FDR < .001.", ha="left", va="bottom", fontsize=8.8)
    save_panel(fig, out_base)


def plot_correlation_panels() -> None:
    sentence_dir = FINAL_MAIN_DIR / "sentence"
    behavior_dir = FINAL_MAIN_DIR / "behavior"
    sentence_rows, participant_rows = build_panel_rows(sentence_dir, behavior_dir)
    save_corr_panel(
        sentence_rows,
        title="A  Sentence-level correlations with PRP score",
        out_base=FIGURE2_DIR / "prp_score_correlation_coefficient_sentence_publication",
    )
    save_corr_panel(
        participant_rows,
        title="B  Participant-level correlations with PRP score",
        out_base=FIGURE2_DIR / "prp_score_correlation_coefficient_participant_publication",
    )


def make_white_transparent(img: np.ndarray, cutoff: float = 0.985) -> np.ndarray:
    rgba = img.copy()
    if rgba.shape[-1] == 3:
        rgba = np.dstack([rgba, np.ones(rgba.shape[:2])])
    white = np.all(rgba[..., :3] > cutoff, axis=2)
    rgba[..., 3] = np.where(white, 0.0, rgba[..., 3])
    return rgba


def signed_surface_maps(positive_img: nib.Nifti1Image, negative_img: nib.Nifti1Image):
    fsaverage = datasets.fetch_surf_fsaverage(mesh="fsaverage5", data_dir=str(PROJECT_ROOT / ".nilearn_data"))
    maps: dict[str, np.ndarray] = {}
    values = []
    for hemi in ("left", "right"):
        pial = fsaverage.pial_left if hemi == "left" else fsaverage.pial_right
        white = fsaverage.white_left if hemi == "left" else fsaverage.white_right
        pos = surface.vol_to_surf(positive_img, pial, inner_mesh=white)
        neg = surface.vol_to_surf(negative_img, pial, inner_mesh=white)
        pos = np.nan_to_num(np.asarray(pos, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
        neg = np.nan_to_num(np.asarray(neg, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
        signed = np.zeros(pos.shape, dtype=float)
        signed[pos > 0] = pos[pos > 0]
        signed[neg > 0] = -neg[neg > 0]
        overlap = (pos > 0) & (neg > 0)
        signed[overlap] = pos[overlap] - neg[overlap]
        maps[hemi] = signed
        values.extend(np.abs(signed[signed != 0]).tolist())
    vmax = float(np.nanpercentile(values, 96)) if values else 1.0
    return fsaverage, maps, max(vmax, 1.0)


def plot_signed_t_surface() -> None:
    positive_img = nib.load(platform_path(SURFACE_RESULT_DIR / "spmT_0001_voxel_0p001_unc_thresholded.nii.gz"))
    negative_img = nib.load(platform_path(SURFACE_RESULT_DIR / "spmT_0002_voxel_0p001_unc_thresholded.nii.gz"))
    fsaverage, maps, vmax = signed_surface_maps(positive_img, negative_img)
    cmap = LinearSegmentedColormap.from_list(
        "paper_signed_t",
        ["#1f5aa6", "#5db3d7", "#f7f7f7", "#f07462", "#c7222a"],
    )
    mesh = {"left": fsaverage.pial_left, "right": fsaverage.pial_right}
    sulc = {"left": fsaverage.sulc_left, "right": fsaverage.sulc_right}
    layout = [
        ("left", "lateral", "Left lateral", 0, 0),
        ("left", "medial", "Left medial", 0, 1),
        ("right", "lateral", "Right lateral", 1, 0),
        ("right", "medial", "Right medial", 1, 1),
    ]

    with tempfile.TemporaryDirectory() as tmpdir, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        view_images = {}
        for i, (hemi, view, _label, _row, _col) in enumerate(layout):
            tmp_png = Path(tmpdir) / f"signed_surface_{i}.png"
            plotting.plot_surf_stat_map(
                surf_mesh=mesh[hemi],
                stat_map=maps[hemi],
                bg_map=sulc[hemi],
                hemi=hemi,
                view=view,
                threshold=1e-12,
                cmap=cmap,
                colorbar=False,
                symmetric_cbar=True,
                vmin=-vmax,
                vmax=vmax,
                alpha=1.0,
                bg_on_data=False,
                title="",
                output_file=platform_path(tmp_png),
            )
            view_images[(hemi, view)] = make_white_transparent(crop_white_margin(plt.imread(tmp_png), pad=8))

    fig = plt.figure(figsize=(8.2, 5.1), facecolor="none")
    grid = fig.add_gridspec(2, 3, width_ratios=[1, 1, 0.055], wspace=0.02, hspace=0.18)
    for hemi, view, label, row, col in layout:
        ax = fig.add_subplot(grid[row, col])
        ax.imshow(view_images[(hemi, view)])
        clear_axis_title(ax)
        ax.axis("off")

    cax = fig.add_subplot(grid[:, 2])
    norm = mcolors.Normalize(vmin=-vmax, vmax=vmax)
    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax)
    cbar.set_label("Signed T", rotation=90)
    cbar.set_ticks([-vmax, -vmax / 2, 0, vmax / 2, vmax])
    cbar.set_ticklabels([f"{-vmax:.1f}", f"{-vmax / 2:.1f}", "0", f"{vmax / 2:.1f}", f"{vmax:.1f}"])
    save_panel(fig, FIGURE2_DIR / "positive_negative_signed_t_surface")


def stable_seed(value: object) -> int:
    return sum((idx + 1) * ord(char) for idx, char in enumerate(str(value))) % (2**32)


def plot_top_cluster_distribution() -> None:
    values = pd.read_csv(TOP_CLUSTER_DIR / "top_cluster_run_beta_long.csv")
    roi_names = list(values["roi_name"].dropna().unique())
    ordered = [roi for roi in ROI_DISPLAY_NAMES if roi in roi_names]
    ordered.extend([roi for roi in roi_names if roi not in ordered])

    fig, axes = plt.subplots(1, len(ordered), figsize=(8.4, 3.0), squeeze=False)
    for i, (ax, roi_name) in enumerate(zip(axes[0], ordered)):
        sub = values.loc[values["roi_name"].eq(roi_name)].copy()
        run_values = [sub.loc[sub["run"].eq(run), "beta"].dropna().to_numpy() for run in range(1, 6)]
        rng = np.random.default_rng(stable_seed(roi_name))
        for run, vals in enumerate(run_values, start=1):
            if len(vals) == 0:
                continue
            jitter = rng.uniform(-0.13, 0.13, size=len(vals))
            ax.scatter(
                np.full(len(vals), run, dtype=float) + jitter,
                vals,
                s=16,
                color="#0f8f83",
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
            medianprops={"color": "#d77a25", "linewidth": 1.2},
            whiskerprops={"color": "#3f3f3f", "linewidth": 0.9},
            capprops={"color": "#3f3f3f", "linewidth": 0.9},
            boxprops={"edgecolor": "#3f3f3f", "linewidth": 0.9},
        )
        for patch in box["boxes"]:
            patch.set_facecolor("#f3f6f5")
            patch.set_alpha(0.82)
        means = [np.nanmean(v) if len(v) else np.nan for v in run_values]
        ax.scatter(range(1, 6), means, color="#111111", marker="D", s=22, zorder=3)
        ax.axhline(0, color="#666666", linewidth=0.8, linestyle="--", zorder=0)
        ax.set_title(ROI_DISPLAY_NAMES.get(roi_name, roi_name), pad=6, fontsize=10.5, fontweight="normal")
        ax.set_xticks(range(1, 6))
        ax.set_xticklabels(PASSAGE_LABELS, rotation=42, ha="right")
        ax.set_xlabel("Reading passage")
        ax.set_ylabel("Contrast estimate (β)" if i == 0 else "")
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        ax.tick_params(length=3)
    fig.subplots_adjust(wspace=0.34, bottom=0.34, left=0.08, right=0.995, top=0.95)
    save_panel(fig, FIGURE2_DIR / "publication_top_cluster_run_beta_distribution")


def main() -> None:
    apply_style()
    FIGURE1_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE2_DIR.mkdir(parents=True, exist_ok=True)
    plot_prp_trajectory()
    plot_main_model_roc_by_fold()
    plot_feature_importance()
    plot_correlation_panels()
    plot_signed_t_surface()
    plot_top_cluster_distribution()
    print(f"Wrote Figure 1 panels to {FIGURE1_DIR}")
    print(f"Wrote Figure 2 panels to {FIGURE2_DIR}")


if __name__ == "__main__":
    main()
