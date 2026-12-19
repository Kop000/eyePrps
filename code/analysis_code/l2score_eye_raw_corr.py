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
    / "all_cv_sentence_predictions_lstm_none_20260518_171105.xlsx"
)
DEFAULT_EYE_FILE = PROJECT_ROOT / "analysis" / "results" / "cv_predictions" / "eyetracking_cleaned_run_0.csv"
DEFAULT_RENAME_FILE = PROJECT_ROOT / "analysis" / "results" / "l2_lhq" / "variable_renaming_table_run_0.xlsx"
DEFAULT_OUT_DIR = (
    PROJECT_ROOT
    / "correct_analysis"
    / "analysis"
    / "results"
    / "label_l2pro_relax"
    / "l2score"
    / "sentence"
)

DEFAULT_FEATURES = [
    "TRIAL_DWELL_TIME",
    "TRIAL_FIXATION_COUNT",
    "Skip_Count",
    "Count_Regress_Out",
]

FEATURE_LABELS = {
    "l2_score": "PRP score",
    "TRIAL_DWELL_TIME": "Sentence Fixation Duration",
    "TRIAL_FIXATION_COUNT": "Sentence Fixation Count",
    "Skip_Count": "Sentence Skip Count",
    "Count_Regress_Out": "Sentence Regression-Out Count",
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


def choose_subject_offset(raw_subjects: pd.Series) -> int:
    valid_subjects = raw_subjects.dropna().astype(int)
    known_ids = set(range(1, 57))
    overlap_no_offset = len(set(valid_subjects.tolist()) & known_ids)
    overlap_minus_52 = len(set((valid_subjects - 52).tolist()) & known_ids)
    return 52 if overlap_minus_52 > overlap_no_offset else 0


def first_valid(series: pd.Series) -> float:
    valid = pd.to_numeric(series, errors="coerce").dropna()
    return float(valid.iloc[0]) if not valid.empty else np.nan


def load_feature_labels(rename_file: Path) -> dict[str, str]:
    labels = FEATURE_LABELS.copy()
    if not rename_file.exists():
        return labels
    try:
        table = pd.read_excel(rename_file, sheet_name="eyetracking")
    except ImportError:
        table = read_excel_openpyxl(rename_file, sheet_name="eyetracking")
    required = {"original_variable", "standardized_label"}
    if not required.issubset(table.columns):
        return labels
    labels.update(
        {
            str(row.original_variable): str(row.standardized_label)
            for row in table.itertuples(index=False)
            if pd.notna(row.original_variable) and pd.notna(row.standardized_label)
        }
    )
    return labels


def load_l2_sentence_scores(pred_file: Path) -> pd.DataFrame:
    pred = read_table(pred_file)
    pred = pred.copy()
    if {"subject_id", "text", "sentence_id", "score_class1_mean"}.issubset(pred.columns):
        pred["subj_raw"] = pd.to_numeric(pred["subject_id"], errors="coerce")
        offset = choose_subject_offset(pred["subj_raw"])
        pred["subj"] = (pred["subj_raw"] - offset).round().astype("Int64")
        pred["text_id"] = pd.to_numeric(pred["text"], errors="coerce").astype("Int64")
        pred["sn"] = pd.to_numeric(pred["sentence_id"], errors="coerce").round().astype("Int64")
        pred["l2_score"] = pd.to_numeric(pred["score_class1_mean"], errors="coerce")
    elif {"participant_id", "text_run", "sentence_id", "prob_class_1"}.issubset(pred.columns):
        pred["subj_raw"] = pd.to_numeric(pred["participant_id"], errors="coerce")
        offset = choose_subject_offset(pred["subj_raw"])
        pred["subj"] = (pred["subj_raw"] - offset).round().astype("Int64")
        pred["text_id"] = pd.to_numeric(pred["text_run"], errors="coerce").astype("Int64")
        pred["sn"] = pd.to_numeric(pred["sentence_id"], errors="coerce").round().astype("Int64")
        pred["l2_score"] = pd.to_numeric(pred["prob_class_1"], errors="coerce")
    elif {"subject", "prediction", "run", "sentence_id"}.issubset(pred.columns):
        pred["subj_raw"] = pred["subject"].apply(parse_subject)
        offset = choose_subject_offset(pred["subj_raw"])
        pred["subj"] = (pred["subj_raw"] - offset).round().astype("Int64")
        pred["text_id"] = pd.to_numeric(pred["run"], errors="coerce").astype("Int64")
        pred["sn"] = pd.to_numeric(pred["sentence_id"], errors="coerce") + 1
        pred["sn"] = pred["sn"].round().astype("Int64")
        pred["l2_score"] = pred["prediction"].apply(parse_l2_score)
    else:
        raise ValueError(
            "Prediction file must contain final score CSV columns, sentence OOF CSV columns, or legacy subject/prediction/run/sentence_id columns."
        )

    l2 = pred[["subj", "text_id", "sn", "l2_score"]].dropna().copy()
    l2["subj"] = l2["subj"].astype(int)
    l2["text_id"] = l2["text_id"].astype(int)
    l2["sn"] = l2["sn"].astype(int)

    l2 = (
        l2.groupby(["subj", "text_id", "sn"], as_index=False)["l2_score"]
        .mean()
        .sort_values(["subj", "text_id", "sn"])
        .reset_index(drop=True)
    )
    return l2


def load_eye_sentence_raw(eye_file: Path, features: list[str]) -> pd.DataFrame:
    eye = pd.read_csv(eye_file)
    required = {"subj", "text_id", "sn", *features}
    missing = required - set(eye.columns)
    if missing:
        raise ValueError(f"Eye-tracking file missing required columns: {sorted(missing)}")

    eye = eye[["subj", "text_id", "sn"] + features].copy()
    for col in ["subj", "text_id", "sn"] + features:
        eye[col] = pd.to_numeric(eye[col], errors="coerce")
    for feature in features:
        eye.loc[eye[feature] == -1, feature] = np.nan

    eye = eye.dropna(subset=["subj", "text_id", "sn"]).copy()
    eye["subj"] = eye["subj"].astype(int) - 52
    eye["text_id"] = eye["text_id"].astype(int)
    eye["sn"] = eye["sn"].astype(int)

    agg_spec = {feature: first_valid for feature in features}
    return (
        eye.groupby(["subj", "text_id", "sn"], as_index=False)
        .agg(agg_spec)
        .sort_values(["subj", "text_id", "sn"])
        .reset_index(drop=True)
    )


def two_way_cluster_robust_test(
    x: pd.Series,
    y: pd.Series,
    cluster_subject: pd.Series,
    cluster_item: pd.Series,
) -> dict[str, float]:
    """Test Pearson r with subject/item two-way clustered standard errors.

    The covariance is computed from the symmetric influence function of the
    Pearson correlation and the Cameron-Gelbach-Miller inclusion-exclusion
    estimator with finite-cluster corrections.  A conservative t reference
    distribution uses min(G_subject, G_item) - 1 degrees of freedom.
    """
    x_values = pd.to_numeric(x, errors="coerce").to_numpy(dtype=float)
    y_values = pd.to_numeric(y, errors="coerce").to_numpy(dtype=float)
    x_sd = float(np.std(x_values, ddof=0))
    y_sd = float(np.std(y_values, ddof=0))
    if len(x_values) < 3 or x_sd <= 0 or y_sd <= 0:
        return {"se": np.nan, "t": np.nan, "df": np.nan, "p": np.nan}

    x_standardized = (x_values - float(np.mean(x_values))) / x_sd
    y_standardized = (y_values - float(np.mean(y_values))) / y_sd
    correlation = float(np.mean(x_standardized * y_standardized))
    influence = (
        x_standardized * y_standardized
        - 0.5
        * correlation
        * (np.square(x_standardized) + np.square(y_standardized))
    )
    n_rows = len(x_standardized)

    subject_codes, subject_levels = pd.factorize(cluster_subject, sort=False)
    item_codes, item_levels = pd.factorize(cluster_item, sort=False)
    intersection = pd.MultiIndex.from_arrays([subject_codes, item_codes])
    intersection_codes, intersection_levels = pd.factorize(intersection, sort=False)

    def cluster_variance(codes: np.ndarray, n_clusters: int) -> float:
        if n_clusters <= 1:
            return np.nan
        summed_scores = 0.0
        for cluster_id in range(n_clusters):
            mask = codes == cluster_id
            cluster_score = float(influence[mask].sum())
            summed_scores += cluster_score**2
        correction = (n_clusters / (n_clusters - 1)) * (
            (n_rows - 1) / (n_rows - 2)
        )
        return float(correction * summed_scores / (n_rows**2))

    subject_variance = cluster_variance(subject_codes, len(subject_levels))
    item_variance = cluster_variance(item_codes, len(item_levels))
    intersection_variance = cluster_variance(
        intersection_codes, len(intersection_levels)
    )
    correlation_variance = (
        subject_variance + item_variance - intersection_variance
    )
    if not np.isfinite(correlation_variance) or correlation_variance <= 0:
        return {"se": np.nan, "t": np.nan, "df": np.nan, "p": np.nan}

    se = float(np.sqrt(correlation_variance))
    t_value = float(correlation / se)
    degrees_freedom = int(min(len(subject_levels), len(item_levels)) - 1)
    p_value = float(2 * stats.t.sf(abs(t_value), degrees_freedom))
    return {
        "se": se,
        "t": t_value,
        "df": degrees_freedom,
        "p": p_value,
    }


def correlate(merged: pd.DataFrame, features: list[str], feature_labels: dict[str, str]) -> pd.DataFrame:
    rows = []
    for feature in features:
        pair = merged[["subj", "text_id", "sn", "l2_score", feature]].dropna()
        item_cluster = pd.MultiIndex.from_frame(pair[["text_id", "sn"]])
        row = {
            "feature": feature,
            "feature_label": feature_labels.get(feature, feature),
            "n": len(pair),
            "l2_mean": pair["l2_score"].mean(),
            "feature_mean_raw": pair[feature].mean(),
            "feature_sd_raw": pair[feature].std(ddof=1),
            "pearson_r": np.nan,
            "pearson_p_iid": np.nan,
            "pearson_p": np.nan,
            "pearson_cluster_se": np.nan,
            "pearson_cluster_t": np.nan,
            "pearson_cluster_df": np.nan,
            "spearman_rho": np.nan,
            "spearman_p_iid": np.nan,
            "spearman_p": np.nan,
            "spearman_cluster_se": np.nan,
            "spearman_cluster_t": np.nan,
            "spearman_cluster_df": np.nan,
        }
        if len(pair) >= 3 and pair["l2_score"].nunique() >= 2 and pair[feature].nunique() >= 2:
            pearson = stats.pearsonr(pair["l2_score"], pair[feature])
            spearman = stats.spearmanr(pair["l2_score"], pair[feature])
            pearson_cluster = two_way_cluster_robust_test(
                pair[feature], pair["l2_score"], pair["subj"], item_cluster
            )
            spearman_cluster = two_way_cluster_robust_test(
                pair[feature].rank(method="average"),
                pair["l2_score"].rank(method="average"),
                pair["subj"],
                item_cluster,
            )
            row["pearson_r"] = pearson.statistic
            row["pearson_p_iid"] = pearson.pvalue
            row["pearson_p"] = pearson_cluster["p"]
            row["pearson_cluster_se"] = pearson_cluster["se"]
            row["pearson_cluster_t"] = pearson_cluster["t"]
            row["pearson_cluster_df"] = pearson_cluster["df"]
            row["spearman_rho"] = spearman.statistic
            row["spearman_p_iid"] = spearman.pvalue
            row["spearman_p"] = spearman_cluster["p"]
            row["spearman_cluster_se"] = spearman_cluster["se"]
            row["spearman_cluster_t"] = spearman_cluster["t"]
            row["spearman_cluster_df"] = spearman_cluster["df"]
        rows.append(row)

    out = pd.DataFrame(rows)
    for p_col, fdr_col in [("pearson_p", "pearson_p_fdr"), ("spearman_p", "spearman_p_fdr")]:
        mask = out[p_col].notna()
        out[fdr_col] = np.nan
        if mask.any():
            out.loc[mask, fdr_col] = multipletests(out.loc[mask, p_col], method="fdr_bh")[1]
    return out


def build_corr_matrices(
    merged: pd.DataFrame,
    features: list[str],
    feature_labels: dict[str, str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    raw_cols = ["l2_score"] + features
    display_cols = [feature_labels.get(col, col) for col in raw_cols]
    n_cols = len(raw_cols)
    r_mat = np.full((n_cols, n_cols), np.nan, dtype=float)
    p_mat = np.full((n_cols, n_cols), np.nan, dtype=float)
    p_iid_mat = np.full((n_cols, n_cols), np.nan, dtype=float)

    for i, col_i in enumerate(raw_cols):
        for j, col_j in enumerate(raw_cols):
            if i == j:
                r_mat[i, j] = 1.0
                p_mat[i, j] = np.nan
                continue
            pair = merged[["subj", "text_id", "sn", col_i, col_j]].dropna()
            if len(pair) < 3 or pair[col_i].nunique() < 2 or pair[col_j].nunique() < 2:
                continue
            result = stats.pearsonr(pair[col_i], pair[col_j])
            r_mat[i, j] = float(result.statistic)
            p_iid_mat[i, j] = float(result.pvalue)
            item_cluster = pd.MultiIndex.from_frame(pair[["text_id", "sn"]])
            robust = two_way_cluster_robust_test(
                pair[col_i], pair[col_j], pair["subj"], item_cluster
            )
            p_mat[i, j] = robust["p"]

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

    corr_df = pd.DataFrame(r_mat, index=display_cols, columns=display_cols)
    p_unc_df = pd.DataFrame(p_mat, index=display_cols, columns=display_cols)
    p_fdr_df = pd.DataFrame(p_fdr_mat, index=display_cols, columns=display_cols)
    p_iid_df = pd.DataFrame(p_iid_mat, index=display_cols, columns=display_cols)
    return corr_df, p_unc_df, p_fdr_df, p_iid_df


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


def save_matrix_heatmap(
    corr_df: pd.DataFrame,
    p_df: pd.DataFrame,
    out_path: Path,
    *,
    title: str,
    footnote: str,
) -> None:
    annot = corr_df.copy().astype(object)
    for i in range(corr_df.shape[0]):
        for j in range(corr_df.shape[1]):
            if i <= j:
                annot.iat[i, j] = ""
                continue
            p_value = p_df.iat[i, j]
            r_value = corr_df.iat[i, j]
            annot.iat[i, j] = "" if pd.isna(r_value) else f"{r_value:.2f}{p_to_stars(p_value)}"

    mask = np.triu(np.ones_like(corr_df, dtype=bool))
    plt.figure(figsize=(6.1, 5.25))
    ax = sns.heatmap(
        corr_df,
        mask=mask,
        vmin=-1,
        vmax=1,
        center=0,
        cmap=sns.diverging_palette(245, 12, s=58, l=54, as_cmap=True),
        annot=False,
        fmt="",
        linewidths=0.5,
        linecolor="white",
        cbar_kws={"label": "Pearson r", "shrink": 0.78, "pad": 0.035},
        annot_kws={"fontsize": 9, "color": "#222222"},
        square=True,
    )
    cbar = ax.collections[0].colorbar
    if cbar is not None:
        cbar.ax.tick_params(labelsize=9)
        cbar.set_label("Pearson r", fontsize=10)
    for i in range(corr_df.shape[0]):
        for j in range(corr_df.shape[1]):
            label = annot.iat[i, j]
            if label:
                r_value = corr_df.iat[i, j]
                text_color = "white" if abs(r_value) >= 0.58 else "#222222"
                ax.text(j + 0.5, i + 0.5, label, ha="center", va="center", fontsize=8, color=text_color)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor", fontsize=9)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=9)
    ax.set_title(title, fontsize=13, pad=20)
    plt.figtext(0.01, 0.01, footnote, ha="left", va="bottom", fontsize=8)
    plt.tight_layout(rect=[0, 0.04, 0.98, 0.95])
    plt.savefig(out_path, dpi=300)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred-file", type=Path, default=DEFAULT_PRED_FILE)
    parser.add_argument("--eye-file", type=Path, default=DEFAULT_EYE_FILE)
    parser.add_argument("--rename-file", type=Path, default=DEFAULT_RENAME_FILE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--features", nargs="+", default=DEFAULT_FEATURES)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="white", font="Arial", rc={"axes.titlesize": 13, "font.size": 9})

    l2 = load_l2_sentence_scores(args.pred_file)
    eye = load_eye_sentence_raw(args.eye_file, args.features)
    merged = l2.merge(eye, on=["subj", "text_id", "sn"], how="inner")
    if merged.empty:
        raise ValueError("No matched rows between L2 sentence predictions and eye-tracking raw features.")

    feature_labels = load_feature_labels(args.rename_file)
    corr = correlate(merged, args.features, feature_labels)
    corr_mat, p_unc_mat, p_fdr_mat, p_iid_mat = build_corr_matrices(
        merged, args.features, feature_labels
    )

    merged_path = args.out_dir / "l2score_eye_raw_sentence_merged.csv"
    corr_path = args.out_dir / "l2score_eye_raw_correlations.csv"
    merged.to_csv(merged_path, index=False, encoding="utf-8-sig")
    try:
        merged.to_excel(args.out_dir / "l2score_eye_raw_sentence_merged.xlsx", index=False)
    except ImportError:
        pass
    corr.to_csv(corr_path, index=False, encoding="utf-8-sig")
    try:
        corr.to_excel(args.out_dir / "l2score_eye_raw_correlations.xlsx", index=False)
    except ImportError:
        pass
    corr_mat.to_csv(args.out_dir / "l2score_eye_raw_pearson_corr_matrix.csv", encoding="utf-8-sig")
    p_unc_mat.to_csv(args.out_dir / "l2score_eye_raw_pearson_p_uncorrected_matrix.csv", encoding="utf-8-sig")
    p_fdr_mat.to_csv(args.out_dir / "l2score_eye_raw_pearson_p_fdr_matrix.csv", encoding="utf-8-sig")
    p_iid_mat.to_csv(args.out_dir / "l2score_eye_raw_pearson_p_iid_matrix.csv", encoding="utf-8-sig")
    save_matrix_heatmap(
        corr_mat,
        p_fdr_mat,
        args.out_dir / "l2score_eye_raw_pearson_heatmap_fdr.png",
        title="PRP Score and Eye-Tracking Features",
        footnote="Two-way cluster-robust: * pFDR < 0.05, ** pFDR < 0.01, *** pFDR < 0.001",
    )
    save_matrix_heatmap(
        corr_mat,
        p_unc_mat,
        args.out_dir / "l2score_eye_raw_pearson_heatmap_nofdr.png",
        title="PRP Score and Eye-Tracking Features",
        footnote="Two-way cluster-robust: * p < 0.05, ** p < 0.01, *** p < 0.001",
    )

    report_lines = [
        "Sentence-level PRP score vs raw eye-movement feature correlations",
        f"pred_file={args.pred_file}",
        f"eye_file={args.eye_file}",
        f"rename_file={args.rename_file}",
        "text_id_source=prediction run column",
        "sn_source=prediction sentence_id + 1",
        f"features={','.join(args.features)}",
        f"n_l2_sentence_rows={len(l2)}",
        f"n_eye_sentence_rows={len(eye)}",
        f"n_matched_rows={len(merged)}",
        f"n_subject_clusters={merged['subj'].nunique()}",
        f"n_sentence_item_clusters={merged[['text_id', 'sn']].drop_duplicates().shape[0]}",
        "primary_inference=two-way cluster-robust t tests clustered by subject and text_id x sn",
        "degrees_of_freedom=min(n_subject_clusters,n_sentence_item_clusters)-1",
        "fdr_family=four PRP-score x eye-movement feature tests",
        "pearson_p_iid=legacy diagnostic only; pearson_p and pearson_p_fdr are cluster-robust",
        "",
        corr.to_string(index=False),
    ]
    report_path = args.out_dir / "l2score_eye_raw_correlation_report.txt"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    print("\n".join(report_lines[:9]))


if __name__ == "__main__":
    main()
