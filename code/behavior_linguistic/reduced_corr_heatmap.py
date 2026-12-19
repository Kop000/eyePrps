#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from statsmodels.stats.multitest import multipletests


def main() -> None:
    in_file = "analysis/subj_l2_score_merged_behav.csv"
    out_dir = "analysis"
    os.makedirs(out_dir, exist_ok=True)

    df = pd.read_csv(in_file)

    # Keep a compact, less-redundant set of core measures.
    keep_cols = [
        "l2_score",
        "Age",
        "ANT Alerting",
        "ANT Orienting",
        "ANT Conflict",
        "LNS Weighted",
        "GSRT Quotient",
        "PPVT Normed",
        "Raven’s Raw Scores",
        "TOH RT",
        "TOH Moves",
        "Astronomy",
        "Engineer",
        "Environment",
        "Math",
        "Physics",
        "Technology",
    ]
    data = df[keep_cols].apply(pd.to_numeric, errors="coerce")

    rename_map = {
        "l2_score": "L2 Probability",
        "Age": "Age Years",
        "ANT Alerting": "ANT Alerting",
        "ANT Orienting": "ANT Orienting",
        "ANT Conflict": "ANT Conflict",
        "LNS Weighted": "LNS Weighted Score",
        "GSRT Quotient": "GSRT Score",
        "PPVT Normed": "PPVT Score",
        "Raven’s Raw Scores": "Raven Raw Correct",
        "TOH RT": "TOH Reaction Time Seconds",
        "TOH Moves": "TOH Extra Moves",
        "Astronomy": "Astronomy Interest",
        "Engineer": "Engineering Interest",
        "Environment": "Environment Interest",
        "Math": "Math Interest",
        "Physics": "Physics Interest",
        "Technology": "Technology Interest",
    }
    data = data.rename(columns=rename_map)

    n_cols = data.shape[1]
    cols = data.columns.tolist()
    r_mat = np.full((n_cols, n_cols), np.nan, dtype=float)
    p_mat = np.full((n_cols, n_cols), np.nan, dtype=float)
    for i in range(n_cols):
        for j in range(i, n_cols):
            pair = data[[cols[i], cols[j]]].dropna()
            if len(pair) < 3:
                continue
            r, p = stats.pearsonr(pair.iloc[:, 0], pair.iloc[:, 1])
            r_mat[i, j] = r
            r_mat[j, i] = r
            p_mat[i, j] = p
            p_mat[j, i] = p

    corr = pd.DataFrame(r_mat, index=cols, columns=cols)
    p_unc_df = pd.DataFrame(p_mat, index=cols, columns=cols)
    upper_mask = np.triu(np.ones_like(p_mat, dtype=bool), k=1)
    flat_p = p_mat[upper_mask]
    flat_mask = np.isfinite(flat_p)
    flat_p_fdr = np.full_like(flat_p, np.nan, dtype=float)
    if flat_mask.any():
        _, corrected, _, _ = multipletests(flat_p[flat_mask], alpha=0.05, method="fdr_bh")
        flat_p_fdr[flat_mask] = corrected
    p_fdr_mat = np.full_like(p_mat, np.nan, dtype=float)
    p_fdr_mat[upper_mask] = flat_p_fdr
    lower_mask = np.tril(np.ones_like(p_mat, dtype=bool), k=-1)
    p_fdr_mat[lower_mask] = p_fdr_mat.T[lower_mask]
    np.fill_diagonal(p_fdr_mat, np.nan)
    p_fdr_df = pd.DataFrame(p_fdr_mat, index=cols, columns=cols)
    corr_csv = os.path.join(out_dir, "l2_behav_pearson_corr_reduced.csv")
    corr.to_csv(corr_csv, encoding="utf-8-sig")
    p_unc_csv = os.path.join(out_dir, "l2_behav_pearson_p_uncorrected_reduced.csv")
    p_fdr_csv = os.path.join(out_dir, "l2_behav_pearson_p_fdr_reduced.csv")
    p_unc_df.to_csv(p_unc_csv, encoding="utf-8-sig")
    p_fdr_df.to_csv(p_fdr_csv, encoding="utf-8-sig")

    annot = corr.copy().astype(object)
    for i in range(n_cols):
        for j in range(n_cols):
            if i == j:
                annot.iat[i, j] = ""
                continue
            pf = p_fdr_df.iat[i, j]
            if pd.isna(pf):
                annot.iat[i, j] = ""
            elif pf < 0.001:
                annot.iat[i, j] = "***"
            elif pf < 0.01:
                annot.iat[i, j] = "**"
            elif pf < 0.05:
                annot.iat[i, j] = "*"
            else:
                annot.iat[i, j] = ""

    plt.figure(figsize=(12, 10))
    sns.heatmap(
        corr,
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        annot=annot,
        fmt="",
        linewidths=0.5,
        linecolor="white",
        cbar_kws={"label": "Pearson correlation", "shrink": 0.82},
        annot_kws={"fontsize": 10, "fontweight": "bold", "color": "black"},
    )
    plt.title("Pearson Correlation Heatmap (Reduced Set, FDR p)")
    plt.tight_layout(rect=(0, 0.03, 1, 1))
    plt.figtext(0.5, 0.01, "* pFDR < .05, ** pFDR < .01, *** pFDR < .001", ha="center", fontsize=10)
    heatmap_png = os.path.join(out_dir, "l2_behav_pearson_heatmap_reduced_fdr.png")
    plt.savefig(heatmap_png, dpi=300)
    plt.close()

    removed_reason = {
        "subj": "Identifier only; not a trait variable.",
        "ID": "Identifier only; duplicates subject index role.",
        "LNS Longest": "Redundant with LNS performance; weighted score is more complete.",
        "LNS Accuracy": "Redundant with LNS performance; weighted score is more complete.",
        "GSRT Raw": "Overlaps with GSRT normed and rank.",
        "GSRT Rank": "Derived from GSRT raw/normed; redundant.",
        "PPVT Raw": "Replaced by PPVT normed score to keep age-standardized vocabulary metric.",
        "Raven’s N Trials": "Denominator-like completion count; less direct than correct score.",
    }
    report = os.path.join(out_dir, "reduced_heatmap_feature_notes.txt")
    with open(report, "w", encoding="utf-8") as f:
        f.write("Kept columns (renamed):\n")
        for old, new in rename_map.items():
            f.write(f"- {old} -> {new}\n")
        f.write("\nRemoved columns and reasons:\n")
        for col, reason in removed_reason.items():
            f.write(f"- {col}: {reason}\n")
        f.write(f"\nOutput corr: {corr_csv}\n")
        f.write(f"Output p_uncorrected: {p_unc_csv}\n")
        f.write(f"Output p_fdr: {p_fdr_csv}\n")
        f.write(f"Output heatmap: {heatmap_png}\n")

    print(corr_csv)
    print(p_unc_csv)
    print(p_fdr_csv)
    print(heatmap_png)
    print(report)


if __name__ == "__main__":
    main()
