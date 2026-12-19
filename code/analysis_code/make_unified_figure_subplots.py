#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Rebuild the ROC, SHAP and PRPS composite from saved results.

No model is fitted and no source data or reported statistics are changed.
Repeat-level ROC geometry follows the existing publication script's interpolation
and repeat-SD band. AUC labels come from the saved metrics tables. SHAP is from
a same-family artifact run, not the exact selected final model run.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".matplotlib_cache"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from plot_style import (
    AXIS_LABEL_SIZE,
    BLUE,
    FIGURE_WIDTH_IN,
    INK,
    LEGEND_SIZE,
    LIGHT_BLUE,
    LIGHT_GRAY,
    LIGHT_RED,
    NEUTRAL_GRAY,
    PASSAGE_TITLE_SIZE,
    RED,
    ROC_REPEAT_COLORS,
    add_panel_heading,
    apply_publication_style,
    save_publication_figure,
    style_plot_axis,
)
from update_prp_publication_figures import FEATURE_LABELS, PACKAGE_DIR

OUTPUT_DIR = PACKAGE_DIR / "figures" / "publication_revision"
LEGACY_PNG = PACKAGE_DIR / "figures" / "unified_subfigures" / "ABC_two_row_composite_unified.png"
LEGACY_PDF = LEGACY_PNG.with_suffix(".pdf")
GROUP_ORDER = ("Lower proficiency", "Higher proficiency")
GROUP_COLORS = {"Lower proficiency": BLUE, "Higher proficiency": RED}
GROUP_FILLS = {"Lower proficiency": LIGHT_BLUE, "Higher proficiency": LIGHT_RED}
PASSAGE_ORDER = (
    "Mars", "Supertanker", "Math", "Global Positioning System", "Electric Circuit"
)


def load_repeat_roc_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    predictions = pd.read_csv(
        PACKAGE_DIR / "predictions" / "participant_oof_predictions_all_repeats.csv"
    )
    by_repeat = pd.read_csv(PACKAGE_DIR / "summary" / "main_model_roc_auc_by_repeat_for_plot.csv")
    summary = pd.read_csv(PACKAGE_DIR / "summary" / "sentence_sequence_metrics_summary.csv")
    repeats = sorted(predictions["repeat"].unique().tolist())
    if repeats != [1, 2, 3, 4, 5] or sorted(by_repeat["repeat"].tolist()) != repeats:
        raise ValueError("The five saved repeat-level OOF ROC inputs do not match.")
    if predictions.groupby("repeat")["participant_id"].nunique().tolist() != [54] * 5:
        raise ValueError("Expected 54 held-out participants in each of five repeats.")
    auc_row = summary.loc[summary["metric"].eq("auc")]
    if len(auc_row) != 1:
        raise ValueError("Saved overall ROC-AUC summary is missing or ambiguous.")
    if not np.isclose(float(auc_row["mean"].iloc[0]), 0.7500689655172413):
        raise ValueError("Saved overall ROC-AUC differs from the reported result.")
    if not np.isclose(float(auc_row["sd"].iloc[0]), 0.05227204062094538):
        raise ValueError("Saved ROC-AUC repeat SD differs from the reported result.")
    return predictions, by_repeat.set_index("repeat"), auc_row.iloc[0]


def draw_roc(ax: plt.Axes, predictions: pd.DataFrame, by_repeat: pd.DataFrame, auc_row: pd.Series):
    mean_fpr = np.linspace(0.0, 1.0, 201)
    tpr_stack: list[np.ndarray] = []
    handles: list[Line2D | Patch] = []
    for index, (repeat, group) in enumerate(predictions.groupby("repeat", sort=True)):
        fpr, tpr, _ = roc_curve(
            group["true_label"].astype(int).to_numpy(),
            group["prob_class_1"].astype(float).to_numpy(),
        )
        interpolated = np.interp(mean_fpr, fpr, tpr)
        interpolated[0] = 0.0
        interpolated[-1] = 1.0
        tpr_stack.append(interpolated)
        line, = ax.step(
            fpr, tpr, where="post", color=ROC_REPEAT_COLORS[index],
            lw=0.9, alpha=0.85, zorder=2,
        )
        saved_auc = float(by_repeat.loc[repeat, "auc"])
        line.set_label(f"Repeat {int(repeat)} (AUC = {saved_auc:.2f})")
        handles.append(line)

    stacked = np.vstack(tpr_stack)
    mean_tpr = stacked.mean(axis=0)
    repeat_sd = stacked.std(axis=0, ddof=1)
    band = ax.fill_between(
        mean_fpr,
        np.maximum(mean_tpr - repeat_sd, 0),
        np.minimum(mean_tpr + repeat_sd, 1),
        color=LIGHT_BLUE, alpha=0.42, lw=0, zorder=1,
        label="±1 SD",
    )
    chance, = ax.plot(
        [0, 1], [0, 1], ls="--", color=NEUTRAL_GRAY, lw=0.8,
        zorder=1, label="Chance",
    )
    mean_line, = ax.plot(
        mean_fpr, mean_tpr, color=BLUE, lw=2.1, zorder=3,
        label=f"Mean ROC (AUC = {float(auc_row['mean']):.2f} ± {float(auc_row['sd']):.2f})",
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ticks = np.linspace(0, 1, 6)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    style_plot_axis(ax, grid_axis="both")
    return [*handles, chance, mean_line, band]


def load_shap_importance() -> pd.DataFrame:
    source = PACKAGE_DIR / "shap_from_artifact_run" / "sentence_sequence_feature_importance_summary.csv"
    summary = pd.read_csv(source)
    tracking = summary.loc[
        ~summary["feature"].astype(str).str.contains("_missing", regex=False)
    ].copy()
    if set(tracking["feature"]) != set(FEATURE_LABELS) or len(tracking) != 4:
        raise ValueError("Expected the four saved eye-tracking SHAP features.")
    tracking["feature_label"] = tracking["feature"].map(FEATURE_LABELS)
    return tracking.sort_values("importance_mean", ascending=False)


def draw_shap(ax: plt.Axes, tracking: pd.DataFrame) -> None:
    ax.barh(
        tracking["feature_label"].tolist()[::-1],
        tracking["importance_mean"].to_numpy(dtype=float)[::-1],
        color=BLUE, edgecolor=INK, linewidth=0.35, height=0.66, zorder=2,
    )
    ax.set_xlim(0, 0.125)
    ax.set_xticks(np.arange(0, 0.121, 0.03))
    ax.set_xlabel("Mean absolute SHAP value")
    ax.tick_params(axis="y", length=0, pad=3, labelsize=8.8)
    style_plot_axis(ax, grid_axis="x")


def load_prps_trajectories() -> pd.DataFrame:
    summary = pd.read_csv(PACKAGE_DIR / "figures" / "prp_score_sentence_trajectory_summary.csv")
    # Two source display names include embedded line breaks; this only changes display.
    summary["display_name"] = (
        summary["text_name"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    )
    names = summary[["text_id", "display_name"]].drop_duplicates().sort_values("text_id")
    if tuple(names["display_name"]) != PASSAGE_ORDER:
        raise ValueError("Saved PRPS trajectory passages differ from the expected five.")
    if set(summary["Group"]) != set(GROUP_ORDER) or summary["sem_prp_score"].isna().any():
        raise ValueError("Saved PRPS group or SEM inputs are incomplete.")
    return summary


def draw_passage(ax: plt.Axes, summary: pd.DataFrame, passage: str, *, show_y_ticks: bool) -> None:
    text_rows = summary.loc[summary["display_name"].eq(passage)]
    for group_name in GROUP_ORDER:
        group = text_rows.loc[text_rows["Group"].eq(group_name)].sort_values("sentence_id")
        x = group["sentence_id"].to_numpy(dtype=float)
        mean = group["mean_prp_score"].to_numpy(dtype=float)
        sem = group["sem_prp_score"].to_numpy(dtype=float)
        ax.fill_between(
            x, mean - sem, mean + sem,
            color=GROUP_FILLS[group_name], alpha=0.52, lw=0, zorder=1,
        )
        ax.plot(x, mean, color=GROUP_COLORS[group_name], lw=1.55, zorder=2)

    ax.set_title(passage, fontsize=PASSAGE_TITLE_SIZE, fontweight="bold", pad=5)
    ax.set_xlim(0, 32)
    ax.set_ylim(0.25, 0.75)
    ax.set_xticks([0, 10, 20, 30])
    ax.set_yticks([0.3, 0.4, 0.5, 0.6, 0.7])
    if not show_y_ticks:
        ax.tick_params(labelleft=False)
    style_plot_axis(ax, grid_axis="y")


def make_figure() -> tuple[plt.Figure, dict[str, object]]:
    apply_publication_style()
    predictions, by_repeat, auc_row = load_repeat_roc_data()
    tracking = load_shap_importance()
    trajectories = load_prps_trajectories()

    fig = plt.figure(figsize=(FIGURE_WIDTH_IN, 8.10), facecolor="white")
    add_panel_heading(fig, "A", "ROC curve of the BiLSTM", left=0.008, center=0.277, y=0.972)
    add_panel_heading(fig, "B", "Eye-tracking feature SHAP importance", left=0.508, center=0.756, y=0.972)
    add_panel_heading(fig, "C", "Sentence-level PRPS trajectories", left=0.008, center=0.500, y=0.565)

    roc_ax = fig.add_axes((0.085, 0.680, 0.345, 0.250))
    roc_handles = draw_roc(roc_ax, predictions, by_repeat, auc_row)
    roc_ax.legend(
        handles=roc_handles,
        labels=[handle.get_label() for handle in roc_handles],
        loc="lower right", ncol=1, frameon=True,
        facecolor="white", edgecolor=LIGHT_GRAY, framealpha=0.96,
        handlelength=1.35, handletextpad=0.35,
        borderpad=0.28, labelspacing=0.12,
        prop={"family": "Arial", "size": 8.0},
    )

    shap_ax = fig.add_axes((0.660, 0.680, 0.305, 0.250))
    draw_shap(shap_ax, tracking)

    top_positions = (0.080, 0.382, 0.684)
    bottom_positions = (0.080, 0.540)
    passage_axes: list[plt.Axes] = []
    for index, passage in enumerate(PASSAGE_ORDER):
        if index < 3:
            bounds = (top_positions[index], 0.350, 0.285, 0.140)
        else:
            bounds = (bottom_positions[index - 3], 0.150, 0.425, 0.140)
        ax = fig.add_axes(bounds)
        draw_passage(ax, trajectories, passage, show_y_ticks=index in (0, 3))
        passage_axes.append(ax)

    fig.text(0.026, 0.320, "PRPS score", ha="center", va="center", rotation=90, fontsize=AXIS_LABEL_SIZE)
    fig.text(0.520, 0.083, "Sentence position", ha="center", va="center", fontsize=AXIS_LABEL_SIZE)
    legend_lines = [
        Line2D([0], [0], color=BLUE, lw=1.7, label="Lower proficiency"),
        Line2D([0], [0], color=RED, lw=1.7, label="Higher proficiency"),
        (
            Patch(facecolor=LIGHT_BLUE, edgecolor="none", alpha=0.65),
            Patch(facecolor=LIGHT_RED, edgecolor="none", alpha=0.65),
        ),
    ]
    fig.legend(
        handles=legend_lines,
        labels=["Lower proficiency", "Higher proficiency", "Shading: ± SEM"],
        handler_map={tuple: HandlerTuple(ndivide=None)},
        loc="lower center", bbox_to_anchor=(0.52, 0.025),
        bbox_transform=fig.transFigure, ncol=3, frameon=False,
        columnspacing=1.5, handlelength=2.0, fontsize=LEGEND_SIZE,
    )
    return fig, {
        "auc_mean": float(auc_row["mean"]),
        "auc_sd": float(auc_row["sd"]),
        "repeat_auc": by_repeat["auc"].to_dict(),
        "shap_values": dict(zip(tracking["feature_label"], tracking["importance_mean"])),
        "passages": [ax.get_title() for ax in passage_axes],
    }


def main() -> None:
    fig, audit = make_figure()
    outputs = save_publication_figure(fig, OUTPUT_DIR, "Figure2_revised")
    LEGACY_PNG.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(OUTPUT_DIR / "Figure2_revised.png", LEGACY_PNG)
    shutil.copyfile(OUTPUT_DIR / "Figure2_revised.pdf", LEGACY_PDF)
    for path in outputs:
        print(path)
    print(f"Updated: {LEGACY_PNG}")
    print(f"Saved-data audit: {audit}")


if __name__ == "__main__":
    main()
