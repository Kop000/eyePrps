#!/usr/bin/env python
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import ast
import re
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from statsmodels.stats.multitest import multipletests


PROJECT_ROOT = Path(__file__).resolve().parents[6]
DEFAULT_PRED_FILE = (
    PROJECT_ROOT
    / "correct_analysis"
    / "results"
    / "l2_pro_relax"
    / "clear"
    / "509_sen"
    / "experiment_20260518_164720"
    / "predictions"
    / "all_cv_subject_predictions_lstm_none_20260518_171105.xlsx"
)
DEFAULT_AGG_FILE = PROJECT_ROOT / "correct_analysis" / "data" / "aggregate" / "raw_aggregate_scores_relaxed.tsv"
DEFAULT_OUT_DIR = (
    PROJECT_ROOT
    / "correct_analysis"
    / "analysis"
    / "results"
    / "label_l2pro_relax"
    / "l2score"
    / "behavior"
)

L2_INDEX_COLS = [
    "Proficiency_L2_relaxed",
    "Immersion_L2_relaxed",
    "Dominance_L2_relaxed",
]

LABELS = {
    "l2_score": "PRP score",
    "Proficiency_L2_relaxed": "L2 Proficiency",
    "Immersion_L2_relaxed": "L2 Immersion",
    "Dominance_L2_relaxed": "L2 Dominance",
}


def parse_subject(value: Any) -> float:
    if pd.isna(value):
        return float("nan")
    text = str(value).strip()
    match = re.search(r"tensor\(([-+]?\d*\.?\d+)", text)
    if match:
        return float(match.group(1))
    match = re.search(r"[-+]?\d*\.?\d+", text)
    if match:
        return float(match.group(0))
    return float("nan")


def parse_l2_score(value: Any) -> float:
    text = str(value).strip()
    if not text:
        return float("nan")
    try:
        obj = ast.literal_eval(text)
        if isinstance(obj, (list, tuple)) and len(obj) >= 2:
            return float(obj[1])
    except Exception:
        pass
    nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", text)
    if len(nums) >= 2:
        return float(nums[1])
    return float("nan")


def read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in {".xlsx", ".xls"}:
        try:
            return pd.read_excel(path)
        except ImportError:
            return read_excel_openpyxl(path)
    return pd.read_csv(path)


def read_excel_openpyxl(path: Path, sheet_name: str | int = 0) -> pd.DataFrame:
    from openpyxl import load_workbook

    wb = load_workbook(path, read_only=True, data_only=True)
    ws = wb[wb.sheetnames[sheet_name]] if isinstance(sheet_name, int) else wb[sheet_name]
    rows = list(ws.iter_rows(values_only=True))
    if not rows:
        return pd.DataFrame()
    header = [str(x) if x is not None else "" for x in rows[0]]
    return pd.DataFrame(rows[1:], columns=header)


def p_to_stars(p_value: float) -> str:
    if pd.isna(p_value):
        return ""
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    return ""


def load_subject_l2_scores(pred_file: Path, behav_ids: set[int]) -> tuple[pd.DataFrame, dict[str, int]]:
    pred = read_table(pred_file)
    pred = pred.copy()
    if {"participant_id", "prob_class_1"}.issubset(pred.columns):
        pred["subject_raw"] = pd.to_numeric(pred["participant_id"], errors="coerce").round().astype("Int64")
        pred["l2_score"] = pd.to_numeric(pred["prob_class_1"], errors="coerce")
    elif {"subject", "prediction"}.issubset(pred.columns):
        pred["subject_raw"] = pred["subject"].apply(parse_subject).round().astype("Int64")
        pred["l2_score"] = pred["prediction"].apply(parse_l2_score)
    else:
        raise ValueError(
            "Prediction file must contain either participant_id/prob_class_1 or subject/prediction columns."
        )

    valid_subjects = pred["subject_raw"].dropna().astype(int)
    overlap_no_offset = len(set(valid_subjects.tolist()) & behav_ids)
    overlap_minus_52 = len(set((valid_subjects - 52).tolist()) & behav_ids)
    subject_offset = 52 if overlap_minus_52 > overlap_no_offset else 0

    pred["subj"] = (pred["subject_raw"] - subject_offset).astype("Int64")
    clean = pred.dropna(subset=["subj", "l2_score"]).copy()
    subj_l2 = (
        clean.groupby("subj", as_index=False)["l2_score"]
        .mean()
        .sort_values("subj")
        .reset_index(drop=True)
    )
    subj_l2["subj"] = subj_l2["subj"].astype(int)
    meta = {
        "pred_rows_total": len(pred),
        "pred_rows_valid": len(clean),
        "subject_offset": subject_offset,
        "overlap_no_offset": overlap_no_offset,
        "overlap_minus_52": overlap_minus_52,
    }
    return subj_l2, meta


def load_l2_indices(agg_file: Path) -> pd.DataFrame:
    agg = pd.read_csv(agg_file, sep="\t")
    required = {"OpenNeuroID", *L2_INDEX_COLS}
    missing = required - set(agg.columns)
    if missing:
        raise ValueError(f"Aggregate file missing required columns: {sorted(missing)}")
    out = agg[["OpenNeuroID"] + L2_INDEX_COLS].copy()
    out["OpenNeuroID"] = pd.to_numeric(out["OpenNeuroID"], errors="coerce").astype("Int64")
    for col in L2_INDEX_COLS:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    return out.dropna(subset=["OpenNeuroID"]).copy()


def build_corr_matrices(data: pd.DataFrame, cols: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    display_cols = [LABELS.get(col, col) for col in cols]
    n_cols = len(cols)
    r_mat = np.full((n_cols, n_cols), np.nan, dtype=float)
    p_mat = np.full((n_cols, n_cols), np.nan, dtype=float)
    n_mat = np.zeros((n_cols, n_cols), dtype=int)

    for i, col_i in enumerate(cols):
        for j, col_j in enumerate(cols):
            if i == j:
                r_mat[i, j] = 1.0
                p_mat[i, j] = np.nan
                n_mat[i, j] = int(data[col_i].notna().sum())
                continue
            pair = data[[col_i, col_j]].dropna()
            n_mat[i, j] = len(pair)
            if len(pair) < 3 or pair[col_i].nunique() < 2 or pair[col_j].nunique() < 2:
                continue
            result = stats.pearsonr(pair[col_i], pair[col_j])
            r_mat[i, j] = float(result.statistic)
            p_mat[i, j] = float(result.pvalue)

    p_fdr_mat = np.full_like(p_mat, np.nan, dtype=float)
    upper_mask = np.triu(np.ones_like(p_mat, dtype=bool), k=1)
    flat_p = p_mat[upper_mask]
    valid = np.isfinite(flat_p)
    flat_fdr = np.full_like(flat_p, np.nan, dtype=float)
    if valid.any():
        flat_fdr[valid] = multipletests(flat_p[valid], method="fdr_bh")[1]
    p_fdr_mat[upper_mask] = flat_fdr
    lower_mask = np.tril(np.ones_like(p_mat, dtype=bool), k=-1)
    p_fdr_mat[lower_mask] = p_fdr_mat.T[lower_mask]

    return (
        pd.DataFrame(r_mat, index=display_cols, columns=display_cols),
        pd.DataFrame(p_mat, index=display_cols, columns=display_cols),
        pd.DataFrame(p_fdr_mat, index=display_cols, columns=display_cols),
        pd.DataFrame(n_mat, index=display_cols, columns=display_cols),
    )


def save_heatmap(corr_df: pd.DataFrame, p_df: pd.DataFrame, out_path: Path, title: str, footnote: str) -> None:
    annot = corr_df.copy().astype(object)
    for i in range(corr_df.shape[0]):
        for j in range(corr_df.shape[1]):
            if i <= j or pd.isna(corr_df.iat[i, j]):
                annot.iat[i, j] = ""
            else:
                annot.iat[i, j] = f"{corr_df.iat[i, j]:.2f}{p_to_stars(p_df.iat[i, j])}"

    mask = np.triu(np.ones_like(corr_df, dtype=bool))
    plt.figure(figsize=(6.0, 5.1))
    ax = sns.heatmap(
        corr_df,
        mask=mask,
        cmap=sns.diverging_palette(245, 12, s=58, l=54, as_cmap=True),
        center=0,
        vmin=-1,
        vmax=1,
        annot=False,
        fmt="",
        linewidths=0.5,
        linecolor="white",
        cbar_kws={"label": "Pearson r", "shrink": 0.90},
        annot_kws={"fontsize": 9, "color": "#222222"},
        square=True,
    )
    cbar = ax.collections[0].colorbar
    if cbar is not None:
        cbar.ax.tick_params(labelsize=10)
        cbar.set_label("Pearson r", fontsize=11)
    for i in range(corr_df.shape[0]):
        for j in range(corr_df.shape[1]):
            label = annot.iat[i, j]
            if label:
                r_val = corr_df.iat[i, j]
                text_color = "white" if abs(r_val) >= 0.58 else "#222222"
                ax.text(j + 0.5, i + 0.5, label, ha="center", va="center", fontsize=9, color=text_color)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor", fontsize=10)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=10)
    plt.title(title, fontsize=16)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred-file", type=Path, default=DEFAULT_PRED_FILE)
    parser.add_argument("--agg-file", type=Path, default=DEFAULT_AGG_FILE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="white", font="Arial")

    indices = load_l2_indices(args.agg_file)
    behav_ids = set(indices["OpenNeuroID"].dropna().astype(int).tolist())
    subj_l2, meta = load_subject_l2_scores(args.pred_file, behav_ids)
    merged = subj_l2.merge(indices, left_on="subj", right_on="OpenNeuroID", how="inner")

    cols = ["l2_score"] + L2_INDEX_COLS
    corr_df, p_unc_df, p_fdr_df, n_df = build_corr_matrices(merged, cols)

    prefix = "subject_l2score_l2_indices"
    subj_l2.to_csv(args.out_dir / f"{prefix}_l2_scores.csv", index=False, encoding="utf-8-sig")
    merged.to_csv(args.out_dir / f"{prefix}_merged.csv", index=False, encoding="utf-8-sig")
    try:
        merged.to_excel(args.out_dir / f"{prefix}_merged.xlsx", index=False)
    except ImportError:
        pass
    corr_df.to_csv(args.out_dir / f"{prefix}_pearson_corr.csv", encoding="utf-8-sig")
    p_unc_df.to_csv(args.out_dir / f"{prefix}_pearson_p_uncorrected.csv", encoding="utf-8-sig")
    p_fdr_df.to_csv(args.out_dir / f"{prefix}_pearson_p_fdr.csv", encoding="utf-8-sig")
    n_df.to_csv(args.out_dir / f"{prefix}_pairwise_n.csv", encoding="utf-8-sig")

    save_heatmap(
        corr_df,
        p_fdr_df,
        args.out_dir / f"{prefix}_pearson_heatmap_fdr.png",
        "PRP Score and L2 Index Correlations",
        "* pFDR < 0.05, ** pFDR < 0.01, *** pFDR < 0.001",
    )
    save_heatmap(
        corr_df,
        p_unc_df,
        args.out_dir / f"{prefix}_pearson_heatmap_nofdr.png",
        "PRP Score and L2 Index Correlations",
        "* p < 0.05, ** p < 0.01, *** p < 0.001",
    )

    report_lines = [
        "Subject-level PRP score and L2 index correlations",
        f"pred_file={args.pred_file}",
        f"agg_file={args.agg_file}",
        f"features={','.join(L2_INDEX_COLS)}",
        f"pred_rows_total={meta['pred_rows_total']}",
        f"pred_rows_valid={meta['pred_rows_valid']}",
        f"subject_offset={meta['subject_offset']}",
        f"overlap_no_offset={meta['overlap_no_offset']}",
        f"overlap_minus_52={meta['overlap_minus_52']}",
        f"n_subject_l2={len(subj_l2)}",
        f"n_aggregate_rows={len(indices)}",
        f"n_merged_subjects={len(merged)}",
        "",
        "Pearson r:",
        corr_df.to_string(),
        "",
        "FDR-corrected p:",
        p_fdr_df.to_string(),
    ]
    (args.out_dir / f"{prefix}_report.txt").write_text("\n".join(report_lines), encoding="utf-8")
    print("\n".join(report_lines[:12]))


if __name__ == "__main__":
    main()
