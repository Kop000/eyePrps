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
from scipy.stats import ttest_ind
from statsmodels.stats.multitest import multipletests


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PRED_FILE = (
    PROJECT_ROOT
    / "correct_analysis"
    / "results"
    / "l2_pro_relax"
    / "clear"
    / "509_sen"
    / "nocount_experiment_20260511_143243"
    / "predictions"
    / "all_cv_sentence_predictions_lstm_none_20260511_145128.xlsx"
)
DEFAULT_TEXT_FILE = PROJECT_ROOT / "analysis" / "data" / "text_data.xlsx"
DEFAULT_STIMULI_FILE = PROJECT_ROOT / "analysis" / "data" / "stimuli_info.xlsx"
DEFAULT_OUT_DIR = (
    PROJECT_ROOT / "correct_analysis" / "analysis" / "results" / "label_l2pro_relax" / "l2score" / "sentence"
)
DEFAULT_GROUP_OUT_DIR = DEFAULT_OUT_DIR / "group"

SENTENCE_LABEL_MAP = {
    "l2_score": "PRP score",
    "complexity_index": "Sentence Complexity Index",
    "flesch_reading_ease": "Flesch Reading Ease",
    "flesch_kincaid_grade": "Flesch-Kincaid Grade",
    "n_words": "Number of Words",
    "mean_word_len": "Mean Word Length",
    "mean_nsyll": "Mean Syllables",
    "mean_aoa": "Mean Age of Acquisition",
    "mean_log_freq_hal": "Mean Log Frequency (HAL)",
    "content_ratio": "Content Word Ratio",
}


def apply_label_mapping(labels: list[str]) -> list[str]:
    out: list[str] = []
    counts: dict[str, int] = {}
    for label in labels:
        mapped = SENTENCE_LABEL_MAP.get(label, label)
        counts[mapped] = counts.get(mapped, 0) + 1
        out.append(f"{mapped} ({counts[mapped]})" if counts[mapped] > 1 else mapped)
    return out


def apply_plot_style() -> None:
    sns.set_theme(
        style="white",
        font="Arial",
        rc={
            "font.size": 10,
            "axes.titlesize": 14,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8,
        },
    )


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


def excel_sheet_names(path: Path) -> list[str]:
    try:
        return pd.ExcelFile(path).sheet_names
    except ImportError:
        from openpyxl import load_workbook

        wb = load_workbook(path, read_only=True, data_only=True)
        return list(wb.sheetnames)


def read_excel_sheet(path: Path, sheet_name: str | int = 0) -> pd.DataFrame:
    try:
        return pd.read_excel(path, sheet_name=sheet_name)
    except ImportError:
        return read_excel_openpyxl(path, sheet_name=sheet_name)


def parse_binary_label(value: Any) -> float:
    text = str(value).strip()
    if not text:
        return float("nan")
    match = re.search(r"[-+]?\d*\.?\d+", text)
    if not match:
        return float("nan")
    try:
        return int(float(match.group(0)))
    except Exception:
        return float("nan")


def zscore(series: pd.Series) -> pd.Series:
    std = series.std(ddof=0)
    if std == 0 or pd.isna(std):
        return series * 0.0
    return (series - series.mean()) / std


def build_global_sentence_lookup_from_stimuli(stimuli_file: Path) -> dict[int, tuple[int, int]]:
    stimuli = read_table(stimuli_file)
    stimuli.columns = stimuli.columns.str.lower()
    required = {"text_id", "sn"}
    if not required.issubset(stimuli.columns):
        raise ValueError(f"Missing required columns in stimuli file: {required - set(stimuli.columns)}")
    sentence_table = (
        stimuli[["text_id", "sn"]]
        .dropna()
        .drop_duplicates()
        .astype({"text_id": int, "sn": int})
        .sort_values(["text_id", "sn"])
        .reset_index(drop=True)
    )
    return {
        idx: (int(row["text_id"]), int(row["sn"]) - 1)
        for idx, row in sentence_table.iterrows()
    }


def build_global_sentence_lookup_from_text(text_file: Path) -> dict[int, tuple[int, int]]:
    rows = []
    for sheet in excel_sheet_names(text_file):
        if sheet.lower() == "sheet":
            continue
        df = read_excel_sheet(text_file, sheet_name=sheet)
        if "SentenceID" not in df.columns:
            continue
        parsed = df["SentenceID"].astype(str).str.extract(r"t\.(\d+)\.(\d+)")
        parsed.columns = ["text_id", "sentence_no"]
        parsed = parsed.dropna().astype(int).drop_duplicates().sort_values(["text_id", "sentence_no"])
        rows.append(parsed)
    if not rows:
        return {}
    sentence_table = pd.concat(rows, ignore_index=True).drop_duplicates().sort_values(["text_id", "sentence_no"]).reset_index(drop=True)
    return {
        idx: (int(row["text_id"]), int(row["sentence_no"]) - 1)
        for idx, row in sentence_table.iterrows()
    }


def restore_text_sentence_ids(pred: pd.DataFrame, stimuli_file: Path, text_file: Path) -> tuple[pd.DataFrame, str]:
    pred = pred.copy()
    text_ids = set(pred["text_id"].dropna().astype(int).tolist())
    if text_ids and text_ids != {0}:
        return pred, "prediction_file"

    lookup: dict[int, tuple[int, int]] = {}
    source = "none"
    if stimuli_file.exists():
        lookup = build_global_sentence_lookup_from_stimuli(stimuli_file)
        source = "stimuli_file"
    elif text_file.exists():
        lookup = build_global_sentence_lookup_from_text(text_file)
        source = "text_data_fallback"

    if not lookup:
        return pred, source

    def decode(global_sentence_id: Any) -> tuple[float, float]:
        if pd.isna(global_sentence_id):
            return (float("nan"), float("nan"))
        try:
            key = int(global_sentence_id)
        except Exception:
            return (float("nan"), float("nan"))
        return lookup.get(key, (float("nan"), float("nan")))

    decoded = pred["sentence_id"].apply(decode)
    pred["text_id"] = decoded.apply(lambda x: x[0])
    pred["sentence_id"] = decoded.apply(lambda x: x[1])
    return pred, source


def load_sentence_features(text_file: Path) -> pd.DataFrame:
    all_rows = []
    for sheet in excel_sheet_names(text_file):
        if sheet.lower() == "sheet":
            continue
        df = read_excel_sheet(text_file, sheet_name=sheet)
        if "SentenceID" not in df.columns or "Word" not in df.columns:
            continue

        tmp = df.copy()
        tmp["Word"] = tmp["Word"].astype(str)
        parsed = tmp["SentenceID"].astype(str).str.extract(r"t\.(\d+)\.(\d+)")
        parsed.columns = ["text_id", "sentence_no"]
        tmp = pd.concat([tmp, parsed], axis=1)
        tmp["text_id"] = pd.to_numeric(tmp["text_id"], errors="coerce")
        tmp["sentence_no"] = pd.to_numeric(tmp["sentence_no"], errors="coerce")
        tmp = tmp.dropna(subset=["text_id", "sentence_no"])
        tmp["text_id"] = tmp["text_id"].astype(int)
        tmp["sentence_id"] = tmp["sentence_no"].astype(int) - 1
        tmp["word_len_char"] = tmp["Word"].str.len()
        all_rows.append(tmp)

    words = pd.concat(all_rows, ignore_index=True)
    for col in ["NSyll", "AoA", "Log_Freq_HAL", "Content_Word"]:
        if col in words.columns:
            words[col] = pd.to_numeric(words[col], errors="coerce")

    grp = words.groupby(["text_id", "sentence_id"], as_index=False)
    sentence_feat = grp.agg(
        n_words=("Word", "size"),
        mean_word_len=("word_len_char", "mean"),
        mean_nsyll=("NSyll", "mean"),
        mean_aoa=("AoA", "mean"),
        mean_log_freq_hal=("Log_Freq_HAL", "mean"),
        content_ratio=("Content_Word", "mean"),
    )
    sentence_feat["complexity_index"] = (
        zscore(sentence_feat["n_words"])
        + zscore(sentence_feat["mean_word_len"])
        + zscore(sentence_feat["mean_nsyll"])
        + zscore(sentence_feat["mean_aoa"])
        - zscore(sentence_feat["mean_log_freq_hal"])
    ) / 5.0
    sentence_feat["flesch_reading_ease"] = 206.835 - 1.015 * sentence_feat["n_words"] - 84.6 * sentence_feat["mean_nsyll"]
    sentence_feat["flesch_kincaid_grade"] = 0.39 * sentence_feat["n_words"] + 11.8 * sentence_feat["mean_nsyll"] - 15.59
    return sentence_feat


def star_mark(p: float) -> str:
    if pd.isna(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def format_p_value(p: float) -> str:
    if pd.isna(p):
        return "NA"
    if p < 0.001:
        return f"{p:.2e}"
    return f"{p:.3f}"


def cohens_d(g0: np.ndarray, g1: np.ndarray) -> float:
    if len(g0) < 2 or len(g1) < 2:
        return np.nan
    v0 = np.var(g0, ddof=1)
    v1 = np.var(g1, ddof=1)
    denom = (len(g0) - 1) + (len(g1) - 1)
    if denom <= 0:
        return np.nan
    pooled = np.sqrt(((len(g0) - 1) * v0 + (len(g1) - 1) * v1) / denom)
    if pooled == 0:
        return np.nan
    return (np.mean(g0) - np.mean(g1)) / pooled


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Correlate sentence-level PRP score with sentence complexity metrics."
    )
    parser.add_argument("--pred-file", type=Path, default=DEFAULT_PRED_FILE)
    parser.add_argument("--text-file", type=Path, default=DEFAULT_TEXT_FILE)
    parser.add_argument("--stimuli-file", type=Path, default=DEFAULT_STIMULI_FILE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--group-out-dir", type=Path, default=DEFAULT_GROUP_OUT_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.group_out_dir.mkdir(parents=True, exist_ok=True)
    apply_plot_style()

    pred = read_table(args.pred_file)
    group_col = "true_lable" if "true_lable" in pred.columns else "true_label" if "true_label" in pred.columns else None
    if group_col is None:
        raise ValueError("Missing group column: expected 'true_lable' or 'true_label'.")

    if {"subject_id", "text", "sentence_id", "score_class1_mean"}.issubset(pred.columns):
        pred["subj_raw"] = pd.to_numeric(pred["subject_id"], errors="coerce")
        valid_subjects = pred["subj_raw"].dropna().astype(int)
        known_ids = set(range(1, 57))
        overlap_no_offset = len(set(valid_subjects.tolist()) & known_ids)
        overlap_minus_52 = len(set((valid_subjects - 52).tolist()) & known_ids)
        subject_offset = 52 if overlap_minus_52 > overlap_no_offset else 0
        pred["subj"] = (pred["subj_raw"] - subject_offset).round().astype("Int64")
        pred["group"] = pred[group_col].apply(parse_binary_label).astype("Int64")
        pred["l2_score"] = pd.to_numeric(pred["score_class1_mean"], errors="coerce")
        pred["text_id"] = pd.to_numeric(pred["text"], errors="coerce").astype("Int64")
        # Sentence-complexity tables use zero-based sentence_id.
        pred["sentence_id"] = (pd.to_numeric(pred["sentence_id"], errors="coerce") - 1).round().astype("Int64")
        text_id_source = "final_sentence_score_csv"
    elif {"participant_id", "text_run", "sentence_id", "prob_class_1"}.issubset(pred.columns):
        pred["subj_raw"] = pd.to_numeric(pred["participant_id"], errors="coerce")
        valid_subjects = pred["subj_raw"].dropna().astype(int)
        known_ids = set(range(1, 57))
        overlap_no_offset = len(set(valid_subjects.tolist()) & known_ids)
        overlap_minus_52 = len(set((valid_subjects - 52).tolist()) & known_ids)
        subject_offset = 52 if overlap_minus_52 > overlap_no_offset else 0
        pred["subj"] = (pred["subj_raw"] - subject_offset).round().astype("Int64")
        pred["group"] = pred[group_col].apply(parse_binary_label).astype("Int64")
        pred["l2_score"] = pd.to_numeric(pred["prob_class_1"], errors="coerce")
        pred["text_id"] = pd.to_numeric(pred["text_run"], errors="coerce").astype("Int64")
        pred["sentence_id"] = (pd.to_numeric(pred["sentence_id"], errors="coerce") - 1).round().astype("Int64")
        text_id_source = "sentence_oof_csv"
    else:
        pred["subj_raw"] = pred["subject"].apply(parse_subject)
        valid_subjects = pred["subj_raw"].dropna().astype(int)
        known_ids = set(range(1, 57))
        overlap_no_offset = len(set(valid_subjects.tolist()) & known_ids)
        overlap_minus_52 = len(set((valid_subjects - 52).tolist()) & known_ids)
        subject_offset = 52 if overlap_minus_52 > overlap_no_offset else 0
        pred["subj"] = (pred["subj_raw"] - subject_offset).round().astype("Int64")
        pred["group"] = pred[group_col].apply(parse_binary_label).astype("Int64")
        pred["l2_score"] = pred["prediction"].apply(parse_l2_score)
        pred["text_id"] = pd.to_numeric(pred["text_id"], errors="coerce").astype("Int64")
        pred["sentence_id"] = pd.to_numeric(pred["sentence_id"], errors="coerce").astype("Int64")
        pred, text_id_source = restore_text_sentence_ids(pred, args.stimuli_file, args.text_file)
        pred["text_id"] = pd.to_numeric(pred["text_id"], errors="coerce").astype("Int64")
        pred["sentence_id"] = pd.to_numeric(pred["sentence_id"], errors="coerce").astype("Int64")

    out_cols = ["subj", "group", "l2_score", "text_id", "sentence_id"]
    score_table = pred[out_cols].dropna().copy()
    score_table_path = args.out_dir / "subj_l2_score_text_sentence.csv"
    score_table_xlsx_path = args.out_dir / "subj_l2_score_text_sentence.xlsx"
    score_table.to_csv(score_table_path, index=False, encoding="utf-8-sig")
    try:
        score_table.to_excel(score_table_xlsx_path, index=False)
    except ImportError:
        pass

    sentence_mean = score_table.groupby(["text_id", "sentence_id"], as_index=False)["l2_score"].mean()
    sentence_feat = load_sentence_features(args.text_file)
    merged = sentence_mean.merge(sentence_feat, on=["text_id", "sentence_id"], how="inner")

    raw_corr_cols = [
        "l2_score",
        "complexity_index",
        "flesch_reading_ease",
        "flesch_kincaid_grade",
        "n_words",
        "mean_word_len",
        "mean_nsyll",
        "mean_aoa",
        "mean_log_freq_hal",
        "content_ratio",
    ]
    data = merged[raw_corr_cols].copy()
    for col in data.columns:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    display_cols = apply_label_mapping(raw_corr_cols)
    data.columns = display_cols

    n_cols = len(display_cols)
    r_mat = np.full((n_cols, n_cols), np.nan, dtype=float)
    p_mat = np.full((n_cols, n_cols), np.nan, dtype=float)
    for i in range(n_cols):
        for j in range(i, n_cols):
            pair = data[[display_cols[i], display_cols[j]]].dropna()
            if len(pair) < 3:
                continue
            r_val, p_val = stats.pearsonr(pair.iloc[:, 0], pair.iloc[:, 1])
            r_mat[i, j] = r_val
            r_mat[j, i] = r_val
            p_mat[i, j] = p_val
            p_mat[j, i] = p_val

    corr = pd.DataFrame(r_mat, index=display_cols, columns=display_cols)
    p_unc_df = pd.DataFrame(p_mat, index=display_cols, columns=display_cols)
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
    p_fdr_df = pd.DataFrame(p_fdr_mat, index=display_cols, columns=display_cols)

    corr_path = args.out_dir / "sentence_complexity_pearson_corr.csv"
    p_unc_path = args.out_dir / "sentence_complexity_pearson_p_uncorrected.csv"
    p_fdr_path = args.out_dir / "sentence_complexity_pearson_p_fdr.csv"
    corr.to_csv(corr_path, encoding="utf-8-sig")
    p_unc_df.to_csv(p_unc_path, encoding="utf-8-sig")
    p_fdr_df.to_csv(p_fdr_path, encoding="utf-8-sig")

    def build_sig_annot(p_df: pd.DataFrame) -> pd.DataFrame:
        ann = corr.copy().astype(object)
        for i in range(n_cols):
            for j in range(n_cols):
                if i <= j:
                    ann.iat[i, j] = ""
                    continue
                pval = p_df.iat[i, j]
                rval = corr.iat[i, j]
                if pd.isna(pval) or pd.isna(rval):
                    ann.iat[i, j] = ""
                elif pval < 0.001:
                    ann.iat[i, j] = f"{rval:.2f}***"
                elif pval < 0.01:
                    ann.iat[i, j] = f"{rval:.2f}**"
                elif pval < 0.05:
                    ann.iat[i, j] = f"{rval:.2f}*"
                else:
                    ann.iat[i, j] = f"{rval:.2f}"
        return ann

    def draw_heatmap(p_df: pd.DataFrame, title: str, footnote: str, out_name: str) -> Path:
        annot = build_sig_annot(p_df)
        mask = np.triu(np.ones_like(corr, dtype=bool))
        plt.figure(figsize=(8.6, 7.4))
        ax = sns.heatmap(
            corr,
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
            annot_kws={"fontsize": 7, "color": "#222222"},
            square=True,
        )
        cbar = ax.collections[0].colorbar
        if cbar is not None:
            cbar.ax.tick_params(labelsize=10)
            cbar.set_label("Pearson r", fontsize=11)
        for i in range(n_cols):
            for j in range(n_cols):
                label = annot.iat[i, j]
                if label:
                    r_val = corr.iat[i, j]
                    text_color = "white" if abs(r_val) >= 0.58 else "#222222"
                    ax.text(j + 0.5, i + 0.5, label, ha="center", va="center", fontsize=7, color=text_color)
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
        ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
        plt.title(title, fontsize=16)
        plt.tight_layout()
        out_path = args.out_dir / out_name
        plt.savefig(out_path, dpi=300)
        plt.close()
        return out_path

    heatmap_path = draw_heatmap(
        p_fdr_df,
        "Sentence Complexity and PRP Score Correlations",
        "* pFDR < 0.05, ** pFDR < 0.01, *** pFDR < 0.001",
        "sentence_complexity_pearson_heatmap_fdr.png",
    )
    heatmap_unc_path = draw_heatmap(
        p_unc_df,
        "Sentence Complexity and PRP Score Correlations",
        "* p < 0.05, ** p < 0.01, *** p < 0.001",
        "sentence_complexity_pearson_heatmap_uncorrected.png",
    )
    heatmap_nofdr_path = draw_heatmap(
        p_unc_df,
        "Sentence Complexity and PRP Score Correlations",
        "* p < 0.05, ** p < 0.01, *** p < 0.001",
        "sentence_complexity_pearson_heatmap_nofdr.png",
    )

    row_level = score_table.merge(sentence_feat, on=["text_id", "sentence_id"], how="inner")
    subj_group_raw = pred[["subj", "group"]].dropna().drop_duplicates()
    subj_group_nuniq = subj_group_raw.groupby("subj")["group"].nunique()
    group_conflict_subjects = int((subj_group_nuniq > 1).sum())
    subj_group = (
        pred[["subj", "group"]]
        .dropna()
        .groupby("subj", as_index=False)["group"]
        .agg(lambda x: int(pd.Series(x).mode().iloc[0]))
    )
    subj_metrics = row_level.groupby("subj", as_index=False)[raw_corr_cols].mean().merge(subj_group, on="subj", how="left")

    group_mean_rows = []
    for group_value in [0, 1]:
        sub = subj_metrics[subj_metrics["group"] == group_value].copy()
        row = {
            "group": group_value,
            "group_label": f"group{group_value}",
            "sample_size": int(len(sub)),
        }
        for feature in raw_corr_cols:
            row[feature] = sub[feature].mean()
        group_mean_rows.append(row)
    group_mean_df = pd.DataFrame(group_mean_rows)
    group_mean_path = args.group_out_dir / "group_mean_summary_table.csv"
    group_mean_df.to_csv(group_mean_path, index=False, encoding="utf-8-sig")

    ttest_rows = []
    for feature in raw_corr_cols:
        pair = subj_metrics[["group", feature]].dropna()
        g0 = pair.loc[pair["group"] == 0, feature].to_numpy(dtype=float)
        g1 = pair.loc[pair["group"] == 1, feature].to_numpy(dtype=float)
        if len(g0) < 2 or len(g1) < 2:
            t_stat = np.nan
            p_val = np.nan
            effect = np.nan
        else:
            t_stat, p_val = ttest_ind(g0, g1, equal_var=False, nan_policy="omit")
            effect = cohens_d(g0, g1)
        ttest_rows.append(
            {
                "feature_raw": feature,
                "feature": SENTENCE_LABEL_MAP.get(feature, feature),
                "group0_mean": np.nanmean(g0) if len(g0) else np.nan,
                "group1_mean": np.nanmean(g1) if len(g1) else np.nan,
                "group0_n": int(len(g0)),
                "group1_n": int(len(g1)),
                "t_stat": t_stat,
                "p_uncorrected": p_val,
                "cohen_d": effect,
                "sig_uncorrected": star_mark(p_val),
            }
        )

    group_ttest_unc = pd.DataFrame(ttest_rows).sort_values(
        ["p_uncorrected", "feature_raw"], na_position="last"
    ).reset_index(drop=True)
    valid_ttest_mask = group_ttest_unc["p_uncorrected"].notna()
    group_ttest_fdr = group_ttest_unc.copy()
    group_ttest_fdr["p_fdr"] = np.nan
    if valid_ttest_mask.any():
        _, p_corr, _, _ = multipletests(
            group_ttest_fdr.loc[valid_ttest_mask, "p_uncorrected"].values,
            alpha=0.05,
            method="fdr_bh",
        )
        group_ttest_fdr.loc[valid_ttest_mask, "p_fdr"] = p_corr
    group_ttest_fdr["sig_fdr"] = group_ttest_fdr["p_fdr"].apply(star_mark)

    group_ttest_unc_path = args.group_out_dir / "group_sentence_metrics_ttest_uncorrected.csv"
    group_ttest_fdr_path = args.group_out_dir / "group_sentence_metrics_ttest_fdr.csv"
    group_ttest_unc.to_csv(group_ttest_unc_path, index=False, encoding="utf-8-sig")
    group_ttest_fdr.to_csv(group_ttest_fdr_path, index=False, encoding="utf-8-sig")

    group_rows = []
    for feature in raw_corr_cols:
        pair = subj_metrics[["group", feature]].dropna()
        n_total = int(len(pair))
        n0 = int((pair["group"] == 0).sum())
        n1 = int((pair["group"] == 1).sum())
        if n_total < 3 or n0 < 2 or n1 < 2:
            group_rows.append(
                {
                    "feature_raw": feature,
                    "feature": SENTENCE_LABEL_MAP.get(feature, feature),
                    "r_group_pointbiserial": np.nan,
                    "p_uncorrected": np.nan,
                    "n_total": n_total,
                    "n0": n0,
                    "n1": n1,
                    "mean_group0": pair.loc[pair["group"] == 0, feature].mean(),
                    "sd_group0": pair.loc[pair["group"] == 0, feature].std(ddof=1),
                    "mean_group1": pair.loc[pair["group"] == 1, feature].mean(),
                    "sd_group1": pair.loc[pair["group"] == 1, feature].std(ddof=1),
                }
            )
            continue
        r_val, p_val = stats.pointbiserialr(pair["group"].astype(float), pair[feature].astype(float))
        group_rows.append(
            {
                "feature_raw": feature,
                "feature": SENTENCE_LABEL_MAP.get(feature, feature),
                "r_group_pointbiserial": float(r_val),
                "p_uncorrected": float(p_val),
                "n_total": n_total,
                "n0": n0,
                "n1": n1,
                "mean_group0": pair.loc[pair["group"] == 0, feature].mean(),
                "sd_group0": pair.loc[pair["group"] == 0, feature].std(ddof=1),
                "mean_group1": pair.loc[pair["group"] == 1, feature].mean(),
                "sd_group1": pair.loc[pair["group"] == 1, feature].std(ddof=1),
            }
        )

    group_corr = pd.DataFrame(group_rows)
    valid_mask = group_corr["p_uncorrected"].notna()
    group_corr["p_fdr"] = np.nan
    if valid_mask.any():
        _, p_corr, _, _ = multipletests(group_corr.loc[valid_mask, "p_uncorrected"].values, alpha=0.05, method="fdr_bh")
        group_corr.loc[valid_mask, "p_fdr"] = p_corr
    group_corr["sig_uncorrected"] = group_corr["p_uncorrected"].apply(star_mark)
    group_corr["sig_fdr"] = group_corr["p_fdr"].apply(star_mark)

    group_corr_path = args.group_out_dir / "group_sentence_metrics_pointbiserial.csv"
    group_corr_xlsx_path = args.group_out_dir / "group_sentence_metrics_pointbiserial.xlsx"
    group_corr.to_csv(group_corr_path, index=False, encoding="utf-8-sig")
    try:
        group_corr.to_excel(group_corr_xlsx_path, index=False)
    except ImportError:
        pass

    plot_tbl = group_corr.dropna(subset=["r_group_pointbiserial"]).copy()
    if not plot_tbl.empty:
        plot_tbl = plot_tbl.sort_values("r_group_pointbiserial")

        def draw_group_bar(star_col: str, p_col: str, title: str, out_name: str) -> Path:
            plt.figure(figsize=(8, max(3.5, 0.45 * len(plot_tbl))))
            ax = sns.barplot(data=plot_tbl, x="r_group_pointbiserial", y="feature", color="#4C72B0")
            ax.axvline(0, color="black", linewidth=0.8)
            ax.set_xlabel("Point-biserial r (group from true_label: 0 vs 1)")
            ax.set_ylabel("Metric")
            ax.set_title(title)
            x_min = float(plot_tbl["r_group_pointbiserial"].min())
            x_max = float(plot_tbl["r_group_pointbiserial"].max())
            x_span = max(x_max - x_min, 0.1)
            pad = 0.12 * x_span
            x_text = x_max + 0.15 * pad
            ax.set_xlim(x_min - 0.25 * pad, x_max + 1.8 * pad)
            for idx, (_, row) in enumerate(plot_tbl.iterrows()):
                ax.text(x_text, idx, f"{row[star_col]} (p={format_p_value(row[p_col])})", va="center", ha="left", fontsize=8, color="black")
            plt.tight_layout()
            out_path = args.group_out_dir / out_name
            plt.savefig(out_path, dpi=300)
            plt.close()
            return out_path

        group_bar_unc_path = draw_group_bar(
            "sig_uncorrected",
            "p_uncorrected",
            "Group vs Sentence Metrics (uncorrected p)",
            "group_sentence_metrics_pointbiserial_uncorrected.png",
        )
        group_bar_fdr_path = draw_group_bar(
            "sig_fdr",
            "p_fdr",
            "Group vs Sentence Metrics (FDR)",
            "group_sentence_metrics_pointbiserial_fdr.png",
        )
    else:
        group_bar_unc_path = Path()
        group_bar_fdr_path = Path()

    violin_df = subj_metrics.copy()
    violin_df["group_label"] = violin_df["group"].map({0: "group0", 1: "group1"})
    violin_long = violin_df[["subj", "group", "group_label"] + raw_corr_cols].melt(
        id_vars=["subj", "group", "group_label"],
        value_vars=raw_corr_cols,
        var_name="feature_raw",
        value_name="value",
    ).dropna(subset=["value"])
    violin_long["feature"] = violin_long["feature_raw"].map(
        lambda x: SENTENCE_LABEL_MAP.get(x, x)
    )

    def draw_group_violin(stats_df: pd.DataFrame, p_col: str, sig_col: str, out_name: str, title: str) -> Path:
        n_features = len(raw_corr_cols)
        ncols = 2
        nrows = int(np.ceil(n_features / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(10.4, 4.1 * nrows))
        axes = np.atleast_1d(axes).reshape(-1)
        palette = {"group0": "#4C72B0", "group1": "#DD8452"}
        for idx, feature in enumerate(raw_corr_cols):
            ax = axes[idx]
            feature_label = SENTENCE_LABEL_MAP.get(feature, feature)
            sub = violin_long[violin_long["feature_raw"] == feature]
            sns.violinplot(
                data=sub,
                x="group_label",
                y="value",
                order=["group0", "group1"],
                inner="box",
                cut=0,
                linewidth=0.8,
                palette=palette,
                ax=ax,
            )
            rng = np.random.default_rng(12345 + idx)
            for xpos, group_name in enumerate(["group0", "group1"]):
                vals = pd.to_numeric(sub.loc[sub["group_label"] == group_name, "value"], errors="coerce").dropna().to_numpy()
                if len(vals):
                    jitter = rng.uniform(-0.12, 0.12, size=len(vals))
                    ax.scatter(
                        np.full(len(vals), xpos) + jitter,
                        vals,
                        color="black",
                        alpha=0.35,
                        s=8,
                        linewidths=0,
                        zorder=3,
                    )
            row = stats_df.loc[stats_df["feature_raw"] == feature].iloc[0]
            p_txt = "p = NA" if pd.isna(row[p_col]) else "p < 0.001" if row[p_col] < 0.001 else f"p = {row[p_col]:.3f}"
            ax.set_title(f"{feature_label}\n{p_txt} {row[sig_col]}".strip())
            ax.set_xlabel("Group")
            ax.set_ylabel("Value")
        for ax in axes[n_features:]:
            ax.remove()
        fig.suptitle(title, y=0.995)
        fig.tight_layout(rect=(0, 0, 1, 0.98))
        out_path = args.group_out_dir / out_name
        plt.savefig(out_path, dpi=300)
        plt.close(fig)
        return out_path

    group_violin_unc_path = draw_group_violin(
        group_ttest_unc,
        "p_uncorrected",
        "sig_uncorrected",
        "group_sentence_metrics_violin_uncorrected.png",
        "Sentence Metrics Group Comparison (uncorrected)",
    )
    group_violin_fdr_path = draw_group_violin(
        group_ttest_fdr,
        "p_fdr",
        "sig_fdr",
        "group_sentence_metrics_violin_fdr.png",
        "Sentence Metrics Group Comparison (FDR)",
    )

    group_report_lines = [
        "# Group-Metric Correlation Report",
        "",
        "## Method",
        f"- Group source column: `{group_col}` from prediction file.",
        "- Group parsed as binary (0/1) and correlated with each metric using point-biserial correlation.",
        "- Subject-level aggregation: each subject's metrics are mean values across available text-sentence rows.",
        f"- Subjects with inconsistent group labels across rows: {group_conflict_subjects}",
        "",
        "## Summary",
        f"- Number of tested metrics: {len(group_corr)}",
        f"- Uncorrected significant (p < 0.05): {int((group_corr['p_uncorrected'] < 0.05).sum())}",
        f"- FDR significant (p < 0.05): {int((group_corr['p_fdr'] < 0.05).sum())}",
        f"- Welch t-test uncorrected significant (p < 0.05): {int((group_ttest_unc['p_uncorrected'] < 0.05).sum())}",
        f"- Welch t-test FDR significant (p < 0.05): {int((group_ttest_fdr['p_fdr'] < 0.05).sum())}",
        "",
        "## Outputs",
        f"- group_mean_table_csv: {group_mean_path.as_posix()}",
        f"- table_csv: {group_corr_path.as_posix()}",
        f"- table_xlsx: {group_corr_xlsx_path.as_posix()}",
        f"- ttest_uncorrected_csv: {group_ttest_unc_path.as_posix()}",
        f"- ttest_fdr_csv: {group_ttest_fdr_path.as_posix()}",
        f"- bar_uncorrected: {group_bar_unc_path.as_posix() if group_bar_unc_path else ''}",
        f"- bar_fdr: {group_bar_fdr_path.as_posix() if group_bar_fdr_path else ''}",
        f"- violin_uncorrected: {group_violin_unc_path.as_posix()}",
        f"- violin_fdr: {group_violin_fdr_path.as_posix()}",
    ]
    group_report_path = args.group_out_dir / "analysis_report.md"
    group_report_path.write_text("\n".join(group_report_lines) + "\n", encoding="utf-8")

    pair_rows = []
    for i in range(n_cols):
        for j in range(i + 1, n_cols):
            r_val = corr.iat[i, j]
            p_val = p_fdr_df.iat[i, j]
            if np.isfinite(r_val) and np.isfinite(p_val):
                pair_rows.append({"A": corr.index[i], "B": corr.columns[j], "r": float(r_val), "p_fdr": float(p_val)})
    pair_rows.sort(key=lambda x: abs(x["r"]), reverse=True)
    top_pairs = pair_rows[:5]
    sig_pairs = sum(1 for row in pair_rows if row["p_fdr"] < 0.05)

    analysis_report_lines = [
        "# Analysis Report",
        "",
        "## Summary",
        f"- Number of variables: {n_cols}",
        f"- Valid correlation pairs: {len(pair_rows)}",
        f"- FDR-significant pairs (p_fdr < 0.05): {sig_pairs}",
        f"- Sentence-level rows after merge: {len(merged)}",
        "",
        "## Strongest Correlations",
    ]
    if top_pairs:
        for row in top_pairs:
            analysis_report_lines.append(f"- {row['A']} vs {row['B']}: r={row['r']:.3f}, p_fdr={row['p_fdr']:.4f}")
    else:
        analysis_report_lines.append("- No valid correlation pairs were available.")
    analysis_report_lines += [
        "",
        "## Notes",
        "- Pearson correlation was used for each variable pair.",
        "- FDR correction used the Benjamini-Hochberg procedure.",
        "- Pairwise deletion was applied, so sample size may differ across pairs.",
        "- Sentence complexity metrics were computed from `analysis/data/text_data.xlsx`.",
    ]
    analysis_report_path = args.out_dir / "analysis_report.md"
    analysis_report_path.write_text("\n".join(analysis_report_lines) + "\n", encoding="utf-8")

    merged_path = args.out_dir / "sentence_l2_with_complexity_features.csv"
    merged_xlsx_path = args.out_dir / "sentence_l2_with_complexity_features.xlsx"
    merged.to_csv(merged_path, index=False, encoding="utf-8-sig")
    try:
        merged.to_excel(merged_xlsx_path, index=False)
    except ImportError:
        pass

    notes = [
        "Metric meanings:",
        "- l2_score: sentence-level proficiency-related processing score (PRP score), i.e., model probability for class index 1.",
        "- n_words: number of words in a sentence.",
        "- mean_word_len: average word length (characters) in the sentence.",
        "- mean_nsyll: average number of syllables per word.",
        "- mean_aoa: average Age-of-Acquisition score of words (higher means learned later).",
        "- mean_log_freq_hal: average log word frequency (HAL); lower means rarer words.",
        "- content_ratio: proportion of content words in the sentence.",
        "- complexity_index: z(n_words)+z(mean_word_len)+z(mean_nsyll)+z(mean_aoa)-z(mean_log_freq_hal), then divided by 5.",
        "- flesch_reading_ease: 206.835 - 1.015*ASL - 84.6*ASW. Lower means harder.",
        "- flesch_kincaid_grade: 0.39*ASL + 11.8*ASW - 15.59. Higher means harder.",
        "",
        "Files:",
        f"- score_table: {score_table_path.as_posix()}",
        f"- score_table_xlsx: {score_table_xlsx_path.as_posix()}",
        f"- merged_sentence_features: {merged_path.as_posix()}",
        f"- merged_sentence_features_xlsx: {merged_xlsx_path.as_posix()}",
        f"- pearson_corr: {corr_path.as_posix()}",
        f"- p_uncorrected: {p_unc_path.as_posix()}",
        f"- p_fdr: {p_fdr_path.as_posix()}",
        f"- heatmap_png: {heatmap_path.as_posix()}",
        f"- heatmap_uncorrected_png: {heatmap_unc_path.as_posix()}",
        f"- heatmap_nofdr_png: {heatmap_nofdr_path.as_posix()}",
        f"- analysis_report: {analysis_report_path.as_posix()}",
        f"- group_corr_table_csv: {group_corr_path.as_posix()}",
        f"- group_corr_table_xlsx: {group_corr_xlsx_path.as_posix()}",
        f"- group_bar_uncorrected: {group_bar_unc_path.as_posix() if group_bar_unc_path else ''}",
        f"- group_bar_fdr: {group_bar_fdr_path.as_posix() if group_bar_fdr_path else ''}",
        f"- group_analysis_report: {group_report_path.as_posix()}",
    ]
    notes_path = args.out_dir / "sentence_complexity_metric_notes.txt"
    notes_path.write_text("\n".join(notes) + "\n", encoding="utf-8")

    summary_lines = [
        "# Sentence-Level Proficiency-Related Processing Score Complexity Correlation",
        "",
        f"- Prediction source: {args.pred_file.as_posix()}",
        f"- Text feature source: {args.text_file.as_posix()}",
        f"- Stimuli file used: {args.stimuli_file.as_posix() if args.stimuli_file.exists() else 'missing'}",
        f"- text_id restoration source: {text_id_source}",
        f"- Subject offset used: {subject_offset}",
        f"- Overlap without offset: {overlap_no_offset}",
        f"- Overlap with minus-52 offset: {overlap_minus_52}",
        f"- Rows in score table: {len(score_table)}",
        f"- Sentence-level merged rows: {len(merged)}",
        f"- Main output directory: {args.out_dir.as_posix()}",
        f"- Group output directory: {args.group_out_dir.as_posix()}",
    ]
    (args.out_dir / "analysis_summary.md").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    print(f"rows_score_table={len(score_table)}")
    print(f"rows_sentence_level={len(merged)}")
    print(f"text_id_source={text_id_source}")
    print(f"score_table={score_table_path}")
    print(f"merged={merged_path}")
    print(f"corr={corr_path}")
    print(f"heatmap={heatmap_path}")
    print(f"group_corr={group_corr_path}")
    print(f"group_report={group_report_path}")
    print(f"notes={notes_path}")
    print("")
    print("Correlation with PRP score:")
    l2_label = SENTENCE_LABEL_MAP.get("l2_score", "l2_score")
    for col in display_cols:
        if col == l2_label:
            continue
        print(f"{col}: {corr.loc[l2_label, col]:.4f}")


if __name__ == "__main__":
    main()
