#!/usr/bin/env python
# -*- coding: utf-8 -*-

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import auc, roc_curve


PROJECT_ROOT = Path(__file__).resolve().parents[3]
PACKAGE_DIR = (
    PROJECT_ROOT
    / "correct_analysis"
    / "results"
    / "l2_pro_relax"
    / "no-attention84"
    / "main_model_final_package_20260810"
)

FEATURE_LABELS = {
    "TRIAL_FIXATION_COUNT": "Fixation count",
    "TRIAL_DWELL_TIME": "Fixation duration",
    "Count_Regress_Out": "Regression-out count",
    "Skip_Count": "Skip count",
}


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 9,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def plot_main_model_roc() -> Path:
    pred_path = PACKAGE_DIR / "predictions" / "participant_oof_predictions_all_repeats.csv"
    out_path = PACKAGE_DIR / "figures" / "main_model_roc_by_repeat_publication.png"
    pred = pd.read_csv(pred_path)

    mean_fpr = np.linspace(0.0, 1.0, 201)
    tpr_stack = []
    auc_values = []

    fig, ax = plt.subplots(figsize=(5.4, 4.5))
    line_colors = ["#8fb9d9", "#e6b98e", "#9fc49a", "#d99a9a", "#b3a2cf"]
    for idx, (repeat, group) in enumerate(pred.groupby("repeat", sort=True)):
        y_true = group["true_label"].astype(int).to_numpy()
        y_score = group["prob_class_1"].astype(float).to_numpy()
        fpr, tpr, _ = roc_curve(y_true, y_score)
        repeat_auc = auc(fpr, tpr)
        auc_values.append(repeat_auc)
        interp_tpr = np.interp(mean_fpr, fpr, tpr)
        interp_tpr[0] = 0.0
        interp_tpr[-1] = 1.0
        tpr_stack.append(interp_tpr)
        ax.plot(
            fpr,
            tpr,
            lw=1.0,
            alpha=0.55,
            color=line_colors[idx % len(line_colors)],
            label=f"Repeat {int(repeat)} (AUC = {repeat_auc:.2f})",
        )

    mean_tpr = np.mean(np.vstack(tpr_stack), axis=0)
    std_tpr = np.std(np.vstack(tpr_stack), axis=0, ddof=1)
    mean_auc = float(np.mean(auc_values))
    sd_auc = float(np.std(auc_values, ddof=1))

    ax.plot([0, 1], [0, 1], linestyle="--", color="#777777", lw=1.1, label="Chance")
    ax.plot(
        mean_fpr,
        mean_tpr,
        color="#2c5aa0",
        lw=2.0,
        label=f"Mean ROC (AUC = {mean_auc:.2f} +/- {sd_auc:.2f})",
    )
    ax.fill_between(
        mean_fpr,
        np.maximum(mean_tpr - std_tpr, 0),
        np.minimum(mean_tpr + std_tpr, 1),
        color="#9aa9b7",
        alpha=0.18,
        label="+/- 1 SD",
        linewidth=0,
    )

    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("Main Model ROC")
    ax.legend(loc="lower right", frameon=True, edgecolor="#d0d0d0")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=600)
    plt.close(fig)
    return out_path


def merge_fold_assignments(pred: pd.DataFrame) -> pd.DataFrame:
    fold_path = PACKAGE_DIR / "folds" / "sentence_sequence_repeated_5fold_assignments.csv"
    folds = pd.read_csv(fold_path)
    merge_cols = ["repeat", "seed", "participant_id"]
    merged = pred.merge(folds[merge_cols + ["fold"]], on=merge_cols, how="left", validate="one_to_one")
    if merged["fold"].isna().any():
        missing = int(merged["fold"].isna().sum())
        raise ValueError(f"Missing fold assignment for {missing} participant predictions.")
    merged["fold"] = merged["fold"].astype(int)
    return merged


def collect_roc_groups(pred: pd.DataFrame, group_col: str) -> tuple[np.ndarray, list[np.ndarray], list[float], list[str]]:
    mean_fpr = np.linspace(0.0, 1.0, 201)
    tpr_stack = []
    auc_values = []
    labels = []
    for group_value, group in pred.groupby(group_col, sort=True):
        y_true = group["true_label"].astype(int).to_numpy()
        y_score = group["prob_class_1"].astype(float).to_numpy()
        fpr, tpr, _ = roc_curve(y_true, y_score)
        group_auc = auc(fpr, tpr)
        interp_tpr = np.interp(mean_fpr, fpr, tpr)
        interp_tpr[0] = 0.0
        interp_tpr[-1] = 1.0
        tpr_stack.append(interp_tpr)
        auc_values.append(float(group_auc))
        labels.append(str(group_value))
    return mean_fpr, tpr_stack, auc_values, labels


def plot_main_model_roc_by_fold() -> Path:
    pred_path = PACKAGE_DIR / "predictions" / "participant_oof_predictions_all_repeats.csv"
    out_path = PACKAGE_DIR / "figures" / "main_model_roc_by_fold_publication.png"
    pred = merge_fold_assignments(pd.read_csv(pred_path))

    mean_fpr, tpr_stack, auc_values, labels = collect_roc_groups(pred, "fold")
    line_colors = ["#8fb9d9", "#e6b98e", "#9fc49a", "#d99a9a", "#b3a2cf"]

    fig, ax = plt.subplots(figsize=(5.4, 4.5))
    for idx, (fold_label, tpr_values, fold_auc) in enumerate(zip(labels, tpr_stack, auc_values)):
        ax.plot(
            mean_fpr,
            tpr_values,
            lw=1.0,
            alpha=0.58,
            color=line_colors[idx % len(line_colors)],
            label=f"Fold {int(fold_label) + 1} (AUC = {fold_auc:.2f})",
        )

    mean_tpr = np.mean(np.vstack(tpr_stack), axis=0)
    std_tpr = np.std(np.vstack(tpr_stack), axis=0, ddof=1)
    mean_auc = float(np.mean(auc_values))
    sd_auc = float(np.std(auc_values, ddof=1))

    ax.plot([0, 1], [0, 1], linestyle="--", color="#777777", lw=1.1, label="Chance")
    ax.plot(mean_fpr, mean_tpr, color="#2c5aa0", lw=2.0, label=f"Mean ROC (AUC = {mean_auc:.2f} +/- {sd_auc:.2f})")
    ax.fill_between(
        mean_fpr,
        np.maximum(mean_tpr - std_tpr, 0),
        np.minimum(mean_tpr + std_tpr, 1),
        color="#9aa9b7",
        alpha=0.16,
        label="+/- 1 SD",
        linewidth=0,
    )
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("Main Model ROC by Fold")
    ax.legend(loc="lower right", frameon=True, edgecolor="#d0d0d0")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=600)
    plt.close(fig)
    return out_path


def plot_main_model_roc_mean_only() -> Path:
    pred_path = PACKAGE_DIR / "predictions" / "participant_oof_predictions_all_repeats.csv"
    out_path = PACKAGE_DIR / "figures" / "main_model_roc_mean_publication.png"
    pred = pd.read_csv(pred_path)
    mean_fpr, tpr_stack, auc_values, _ = collect_roc_groups(pred, "repeat")
    mean_tpr = np.mean(np.vstack(tpr_stack), axis=0)
    std_tpr = np.std(np.vstack(tpr_stack), axis=0, ddof=1)
    mean_auc = float(np.mean(auc_values))
    sd_auc = float(np.std(auc_values, ddof=1))

    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    ax.plot([0, 1], [0, 1], linestyle="--", color="#777777", lw=1.1, label="Chance")
    ax.fill_between(
        mean_fpr,
        np.maximum(mean_tpr - std_tpr, 0),
        np.minimum(mean_tpr + std_tpr, 1),
        color="#9aa9b7",
        alpha=0.18,
        label="+/- 1 SD",
        linewidth=0,
    )
    ax.plot(mean_fpr, mean_tpr, color="#2c5aa0", lw=2.1, label=f"Mean ROC (AUC = {mean_auc:.2f} +/- {sd_auc:.2f})")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("Main Model ROC")
    ax.legend(loc="lower right", frameon=True, edgecolor="#d0d0d0")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=600)
    plt.close(fig)
    return out_path


def plot_tracking_feature_shap() -> tuple[Path, Path]:
    shap_dir = PACKAGE_DIR / "shap_from_artifact_run"
    summary_path = shap_dir / "sentence_sequence_feature_importance_summary.csv"
    out_csv = shap_dir / "sentence_sequence_tracking_feature_importance_summary.csv"
    out_path = shap_dir / "sentence_sequence_feature_importance_publication.png"

    summary = pd.read_csv(summary_path)
    tracking = summary[~summary["feature"].astype(str).str.contains("_missing", case=False, regex=False)].copy()
    tracking["feature_label"] = tracking["feature"].map(FEATURE_LABELS).fillna(tracking["feature"])
    tracking = tracking.sort_values("importance_mean", ascending=False)
    tracking.to_csv(out_csv, index=False, encoding="utf-8-sig")

    ordered = tracking.sort_values("importance_mean", ascending=True)
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    ax.barh(
        ordered["feature_label"],
        ordered["importance_mean"],
        color="#6f9fc8",
        edgecolor="#4f6f8a",
        linewidth=0.6,
    )
    ax.set_xlabel("Mean absolute SHAP value")
    ax.set_ylabel("")
    ax.set_title("Tracking Feature Importance")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", color="#e6e6e6", linewidth=0.7)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=600)
    plt.close(fig)
    return out_path, out_csv


def cleanup_pdf_outputs() -> None:
    for path in [
        PACKAGE_DIR / "figures" / "main_model_roc_by_repeat_publication.pdf",
        PACKAGE_DIR / "shap_from_artifact_run" / "sentence_sequence_feature_importance_publication.pdf",
    ]:
        if path.exists():
            path.unlink()


def main() -> None:
    apply_style()
    roc_path = plot_main_model_roc()
    roc_fold_path = plot_main_model_roc_by_fold()
    roc_mean_path = plot_main_model_roc_mean_only()
    shap_path, shap_csv = plot_tracking_feature_shap()
    cleanup_pdf_outputs()
    print(f"ROC: {roc_path}")
    print(f"ROC by fold: {roc_fold_path}")
    print(f"ROC mean: {roc_mean_path}")
    print(f"SHAP: {shap_path}")
    print(f"SHAP summary: {shap_csv}")


if __name__ == "__main__":
    main()
