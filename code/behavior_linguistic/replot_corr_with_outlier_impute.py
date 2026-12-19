#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def iqr_outlier_mask(series: pd.Series) -> pd.Series:
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    if pd.isna(iqr) or iqr == 0:
        return pd.Series(False, index=series.index)
    low = q1 - 1.5 * iqr
    high = q3 + 1.5 * iqr
    return (series < low) | (series > high)


def impute_and_plot(df: pd.DataFrame, method: str, out_dir: str) -> None:
    work = df.copy()
    numeric_cols = [c for c in work.columns if c not in ["subj", "ID"]]
    outlier_counts = {}

    for col in numeric_cols:
        s = pd.to_numeric(work[col], errors="coerce")
        mask = iqr_outlier_mask(s.dropna())
        full_mask = pd.Series(False, index=s.index)
        full_mask.loc[mask.index] = mask
        outlier_counts[col] = int(full_mask.sum())
        if outlier_counts[col] == 0:
            work[col] = s
            continue
        fill_val = s.mean() if method == "mean" else s.median()
        s.loc[full_mask] = fill_val
        work[col] = s

    cleaned_csv = os.path.join(out_dir, f"subj_l2_score_merged_behav_iqr_{method}.csv")
    work.to_csv(cleaned_csv, index=False, encoding="utf-8-sig")

    corr = work[numeric_cols].corr(method="pearson")
    corr_csv = os.path.join(out_dir, f"l2_behav_pearson_corr_iqr_{method}.csv")
    corr.to_csv(corr_csv, encoding="utf-8-sig")

    plt.figure(figsize=(14, 12))
    sns.heatmap(corr, cmap="coolwarm", center=0)
    plt.title(f"Pearson Correlation Heatmap (IQR outliers -> {method})")
    plt.tight_layout()
    heatmap_png = os.path.join(out_dir, f"l2_behav_pearson_heatmap_iqr_{method}.png")
    plt.savefig(heatmap_png, dpi=300)
    plt.close()

    report_txt = os.path.join(out_dir, f"iqr_outlier_impute_report_{method}.txt")
    with open(report_txt, "w", encoding="utf-8") as f:
        f.write(f"method={method}\n")
        f.write(f"input_rows={len(df)}\n")
        for col in numeric_cols:
            f.write(f"{col}: outliers_replaced={outlier_counts[col]}\n")
        f.write(f"output_cleaned_csv={cleaned_csv}\n")
        f.write(f"output_corr_csv={corr_csv}\n")
        f.write(f"output_heatmap={heatmap_png}\n")


def main() -> None:
    out_dir = "analysis"
    os.makedirs(out_dir, exist_ok=True)
    input_csv = os.path.join(out_dir, "subj_l2_score_merged_behav.csv")
    df = pd.read_csv(input_csv)
    impute_and_plot(df, "median", out_dir)
    impute_and_plot(df, "mean", out_dir)
    print("Done")


if __name__ == "__main__":
    main()
