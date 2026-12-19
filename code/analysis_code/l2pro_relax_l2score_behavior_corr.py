from __future__ import annotations

import argparse
import ast
import os
import re
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[3] / ".matplotlib_cache"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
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
DEFAULT_BEHAV_FILE = PROJECT_ROOT / "analysis" / "data" / "L2behav_sort.xlsx"
DEFAULT_RENAME_TABLE = (
    PROJECT_ROOT / "analysis" / "total75,632_subjnum53" / "variable_renaming_table_run_0.csv"
)
DEFAULT_OUT_DIR = (
    PROJECT_ROOT / "correct_analysis" / "analysis" / "results" / "label_l2pro_relax" / "l2score"
)

DEFAULT_LABEL_OVERRIDES = {
    "l2_score": "PRP score",
    "ANT Alerting": "Alerting network efficiency",
    "ANT Orienting": "Orienting network efficiency",
    "ANT Conflict": "Executive-control efficiency",
    "LNS Longest": "LNS Longest Span",
    "LNS Accuracy": "LNS Accuracy",
    "LNS Weighted": "Verbal working memory",
    "GSRT Quotient": "Reading comprehension",
    "GSRT Rank": "GSRT Percentile Rank",
    "PPVT Normed": "Receptive English vocabulary",
    "PPVT Raw": "Receptive English vocabulary",
    "Raven's Raw Scores": "Nonverbal abstract reasoning",
    "Raven’s Raw Scores": "Raven Raw Score",
    "Raven鈥檚 Raw Scores": "Raven Raw Score",
    "TOH Moves": "Planning efficiency",
}

BEHAV_DROP_COLUMNS = [
    "Astronomy",
    "Engineer",
    "Environment",
    "Math",
    "Physics",
    "Technology",
    "GSRT Raw",
    "Age",
    "Raven鈥檚 Raw Scores",
    "Raven’s Raw Scores",
    "PPVT Raw",
]


def normalize_key(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    text = (
        text.replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("`", "'")
        .replace("\u201d", '"')
        .replace("\u201c", '"')
        .replace("\u00b4", "'")
        .replace("\u02bc", "'")
        .replace("\u02bb", "'")
    )
    return re.sub(r"\s+", " ", text)


BEHAV_DROP_COLUMNS = [
    col
    for col in BEHAV_DROP_COLUMNS
    if normalize_key(col) != "Raven's Raw Scores"
] + [
    "GSRT Rank",
    "LNS Longest",
    "LNS Accuracy",
    "Raven’s N Trials",
    "TOH RT",
]


def load_variable_rename_map(path: Path, sheet_name: str = "behav") -> dict[str, str]:
    if not path.exists():
        return {}

    ext = path.suffix.lower()
    if ext in {".xlsx", ".xls"}:
        try:
            df = pd.read_excel(path, sheet_name=sheet_name)
        except ImportError:
            df = read_excel_openpyxl(path, sheet_name=sheet_name)
    else:
        df = pd.read_csv(path)

    if not {"original_variable", "standardized_label"}.issubset(df.columns):
        return {}

    mapping: dict[str, str] = {}
    for _, row in df.iterrows():
        key = normalize_key(row.get("original_variable", ""))
        val = str(row.get("standardized_label", "")).strip()
        if key and val:
            mapping[key] = val
    return mapping


def apply_label_mapping(labels: list[str], mapping: dict[str, str]) -> list[str]:
    out: list[str] = []
    counts: dict[str, int] = {}
    for label in labels:
        key = normalize_key(label)
        mapped = DEFAULT_LABEL_OVERRIDES.get(key, mapping.get(key, label))
        counts[mapped] = counts.get(mapped, 0) + 1
        out.append(f"{mapped} ({counts[mapped]})" if counts[mapped] > 1 else mapped)
    return out


def apply_plot_style() -> None:
    sns.set_theme(
        style="white",
        font="Arial",
        rc={
            "font.size": 10,
            "axes.titlesize": 16,
            "axes.labelsize": 10,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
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


def load_subject_scores(pred_file: Path, behav_ids_set: set[int]) -> tuple[pd.DataFrame, dict[str, Any]]:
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
    overlap_no_offset = len(set(valid_subjects.tolist()) & behav_ids_set)
    overlap_minus_52 = len(set((valid_subjects - 52).tolist()) & behav_ids_set)
    subject_offset = 52 if overlap_minus_52 > overlap_no_offset else 0

    pred["subj"] = (pred["subject_raw"] - subject_offset).astype("Int64")
    pred_clean = pred.dropna(subset=["subj", "l2_score"]).copy()
    pred_agg = (
        pred_clean.groupby("subj", as_index=False)["l2_score"].mean().sort_values("subj")
    )
    meta = {
        "pred_rows_total": len(pred),
        "pred_rows_valid": len(pred_clean),
        "subject_offset": subject_offset,
        "overlap_no_offset": overlap_no_offset,
        "overlap_minus_52": overlap_minus_52,
    }
    return pred_agg, meta


def build_analysis_report(
    corr_df: pd.DataFrame,
    p_unc_df: pd.DataFrame,
    p_fdr_df: pd.DataFrame,
    merged_rows: int,
    rename_table: Path,
) -> list[str]:
    pair_rows = []
    n_cols = len(corr_df.columns)
    total_tests = int(np.isfinite(p_unc_df.to_numpy()[np.triu(np.ones_like(p_unc_df, dtype=bool), k=1)]).sum())
    for i in range(n_cols):
        for j in range(i + 1, n_cols):
            r_val = corr_df.iat[i, j]
            p_val = p_fdr_df.iat[i, j]
            if np.isfinite(r_val) and np.isfinite(p_val):
                pair_rows.append(
                    {
                        "A": corr_df.index[i],
                        "B": corr_df.columns[j],
                        "r": float(r_val),
                        "p_fdr": float(p_val),
                    }
                )

    pair_rows.sort(key=lambda x: abs(x["r"]), reverse=True)
    top_pairs = pair_rows[:5]
    sig_pairs = sum(1 for row in pair_rows if row["p_fdr"] < 0.05)

    lines = [
        "# Analysis Report",
        "",
        "## Summary",
        f"- Number of variables: {n_cols}",
        f"- Valid correlation pairs: {len(pair_rows)}",
        f"- FDR-significant pairs (p_fdr < 0.05): {sig_pairs}",
        f"- Merged participant count: {merged_rows}",
        "",
        "## Strongest Correlations",
    ]
    if top_pairs:
        for row in top_pairs:
            lines.append(
                f"- {row['A']} vs {row['B']}: r={row['r']:.3f}, p_fdr={row['p_fdr']:.4f}"
            )
    else:
        lines.append("- No valid correlation pairs were available.")

    lines += [
        "",
        "## Notes",
        "- Pearson correlation was used for each variable pair.",
        f"- FDR correction used the Benjamini-Hochberg procedure across all valid off-diagonal variable pairs in the correlation matrix (upper triangle only, {total_tests} tests in total).",
        "- Pairwise deletion was applied, so sample size may differ across pairs.",
        f"- Variable label reference: {rename_table.as_posix()}",
    ]
    return lines


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Correlate sentence-level PRP score with behavioral measures."
    )
    parser.add_argument("--pred-file", type=Path, default=DEFAULT_PRED_FILE)
    parser.add_argument("--behav-file", type=Path, default=DEFAULT_BEHAV_FILE)
    parser.add_argument("--rename-table", type=Path, default=DEFAULT_RENAME_TABLE)
    parser.add_argument("--rename-sheet", default="behav")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--ppvt-raw",
        action="store_true",
        help="Use PPVT-4 raw scores in place of the invalid PPVT Normed field; "
             "write to a separate --out-dir to preserve the legacy results.",
    )
    parser.add_argument(
        "--ppvt-age-partial",
        action="store_true",
        help="Use the saved PPVT-raw participant merge and source Age column to "
             "calculate one age-adjusted PRPS/PPVT Raw partial Pearson correlation.",
    )
    return parser.parse_args()


def run_ppvt_age_partial(args: argparse.Namespace) -> None:
    """Age sensitivity for the saved participant-level PPVT Raw finding only."""
    behavior_dir = args.out_dir / "behavior"
    merged_path = behavior_dir / "subj_l2_score_merged_behav.csv"
    matrix_path = behavior_dir / "l2_behav_pearson_corr.csv"
    p_matrix_path = behavior_dir / "l2_behav_pearson_p_uncorrected.csv"
    merged = read_table(merged_path)
    behavior = read_table(args.behav_file)
    required_merged = {"ID", "l2_score", "PPVT Raw"}
    required_behavior = {"ID", "Age", "PPVT Raw", "PPVT Normed"}
    if not required_merged.issubset(merged) or not required_behavior.issubset(behavior):
        raise ValueError("Saved merge or source workbook lacks ID, prediction, PPVT Raw, or Age.")
    if merged["ID"].duplicated().any() or behavior["ID"].duplicated().any():
        raise ValueError("Participant IDs must be unique in both inputs.")
    selected = merged[["ID", "l2_score", "PPVT Raw"]].merge(
        behavior[["ID", "Age", "PPVT Raw", "PPVT Normed"]],
        on="ID", how="left", validate="one_to_one", suffixes=("_saved", "_source"),
    )
    numeric = ["l2_score", "PPVT Raw_saved", "PPVT Raw_source", "Age", "PPVT Normed"]
    selected[numeric] = selected[numeric].apply(pd.to_numeric, errors="coerce")
    if len(selected) != 54 or not np.isfinite(selected[numeric].to_numpy(dtype=float)).all():
        raise ValueError("The age sensitivity requires 54 complete participant records.")
    if not np.allclose(selected["PPVT Raw_saved"], selected["PPVT Raw_source"]):
        raise ValueError("Saved PPVT Raw values differ from the source workbook.")
    if not np.allclose(selected["PPVT Normed"], selected["Age"]):
        raise ValueError("The audited PPVT Normed/Age duplication has changed.")

    prediction = selected["l2_score"].to_numpy(dtype=float)
    ppvt_raw = selected["PPVT Raw_saved"].to_numpy(dtype=float)
    age = selected["Age"].to_numpy(dtype=float)
    raw = stats.pearsonr(prediction, ppvt_raw)
    saved_r = float(pd.read_csv(matrix_path, index_col=0).loc[
        "PRP score", "Receptive English vocabulary"
    ])
    saved_p = float(pd.read_csv(p_matrix_path, index_col=0).loc[
        "PRP score", "Receptive English vocabulary"
    ])
    if not (np.isclose(raw.statistic, saved_r, atol=1e-12) and
            np.isclose(raw.pvalue, saved_p, atol=1e-12)):
        raise ValueError("Saved PRPS/PPVT Raw Pearson result does not match the input rows.")

    # Partial Pearson r is the correlation of the two OLS residual vectors.
    design = np.column_stack([np.ones(len(age)), age])
    prediction_resid = prediction - design @ np.linalg.lstsq(design, prediction, rcond=None)[0]
    ppvt_resid = ppvt_raw - design @ np.linalg.lstsq(design, ppvt_raw, rcond=None)[0]
    partial_r = float(np.corrcoef(prediction_resid, ppvt_resid)[0, 1])
    df = len(selected) - 1 - 2  # N - one covariate - 2
    t_stat = float(partial_r * np.sqrt(df / (1 - partial_r**2)))
    partial_p = float(2 * stats.t.sf(abs(t_stat), df))
    z_se = 1 / np.sqrt(len(selected) - 1 - 3)
    ci_low, ci_high = np.tanh(np.arctanh(partial_r) + np.array([-1, 1]) * 1.96 * z_se)
    age_prediction = stats.pearsonr(age, prediction)
    age_ppvt = stats.pearsonr(age, ppvt_raw)

    output_dir = behavior_dir / "ppvt_age_partial"
    output_dir.mkdir(parents=True, exist_ok=True)
    row = {
        "analysis": "PRPS vs PPVT Raw controlling Age",
        "n": len(selected),
        "age_unit": "reported integer years",
        "partial_pearson_r": partial_r,
        "t": t_stat,
        "df": df,
        "p_two_sided_uncorrected": partial_p,
        "fisher_95ci_low_approx": ci_low,
        "fisher_95ci_high_approx": ci_high,
        "unadjusted_pearson_r": float(raw.statistic),
        "unadjusted_p": float(raw.pvalue),
        "age_prediction_r": float(age_prediction.statistic),
        "age_prediction_p": float(age_prediction.pvalue),
        "age_ppvt_raw_r": float(age_ppvt.statistic),
        "age_ppvt_raw_p": float(age_ppvt.pvalue),
    }
    csv_path = output_dir / "prediction_ppvt_raw_age_partial_correlation.csv"
    pd.DataFrame([row]).to_csv(csv_path, index=False, encoding="utf-8-sig")
    report = [
        "# Prediction–PPVT Raw association controlling Age",
        "",
        f"- Sample: {len(selected)} participants; no missing prediction, PPVT Raw, or Age values.",
        f"- Source predictions/PPVT Raw: `{merged_path.as_posix()}`.",
        f"- Source Age and PPVT Raw cross-check: `{args.behav_file.as_posix()}`; joined one-to-one on `ID`.",
        "- Age is recorded in integer years. `PPVT Normed` equals Age in this workbook and was not used as a vocabulary score.",
        "- Method: residualize PRPS and PPVT Raw separately against an intercept and Age, then correlate the residuals. The two-sided partial-correlation t test uses df = N - 3 = 51.",
        "- The unadjusted Pearson r and p were checked against the saved PPVT-raw correlation matrices.",
        "- This is a single targeted sensitivity test; its p value is uncorrected and is not a replacement for the Figure 3B eight-test FDR q value.",
        "",
        "| Association | r | p |",
        "|---|---:|---:|",
        f"| PRPS–PPVT Raw, unadjusted | {raw.statistic:.10f} | {raw.pvalue:.10g} |",
        f"| PRPS–PPVT Raw, controlling Age | {partial_r:.10f} | {partial_p:.10g} |",
        f"| Age–PRPS | {age_prediction.statistic:.10f} | {age_prediction.pvalue:.10g} |",
        f"| Age–PPVT Raw | {age_ppvt.statistic:.10f} | {age_ppvt.pvalue:.10g} |",
        "",
        f"Partial-correlation test: t({df}) = {t_stat:.6f}; approximate Fisher 95% CI [{ci_low:.6f}, {ci_high:.6f}].",
        "",
        "The positive PRPS–PPVT Raw association remains after linear adjustment for reported Age. The age-adjusted coefficient is larger than the unadjusted coefficient; this sensitivity check does not establish causality or replace official age-normed PPVT scoring.",
    ]
    report_path = output_dir / "analysis_report.md"
    report_path.write_text("\n".join(report) + "\n", encoding="utf-8")
    print(csv_path)
    print(report_path)


def main() -> None:
    args = parse_args()
    if args.ppvt_age_partial:
        run_ppvt_age_partial(args)
        return
    out_dir = args.out_dir
    behavior_out_dir = out_dir / "behavior"
    out_dir.mkdir(parents=True, exist_ok=True)
    behavior_out_dir.mkdir(parents=True, exist_ok=True)

    apply_plot_style()

    pred = read_table(args.pred_file)
    behav = read_table(args.behav_file)

    behav = behav.copy()
    if args.ppvt_raw:
        if "PPVT Raw" not in behav.columns or "PPVT Normed" not in behav.columns:
            raise ValueError("PPVT-raw revision requires both source PPVT columns for audit.")
        if "Age" in behav.columns:
            normed = pd.to_numeric(behav["PPVT Normed"], errors="coerce")
            age = pd.to_numeric(behav["Age"], errors="coerce")
            valid = normed.notna() & age.notna()
            if not valid.any() or not np.allclose(normed[valid], age[valid]):
                raise ValueError("Source PPVT Normed no longer matches the audited Age column.")
    if "Gender" in behav.columns:
        behav = behav.drop(columns=["Gender"])
    behav["ID"] = pd.to_numeric(behav["ID"], errors="coerce").astype("Int64")
    excluded = "PPVT Normed" if args.ppvt_raw else "PPVT Raw"
    drop_cols = [col for col in BEHAV_DROP_COLUMNS if col in behav.columns and col != "PPVT Raw"]
    drop_cols.append(excluded)
    behav = behav.drop(columns=drop_cols)
    for col in behav.columns:
        if col != "ID":
            behav[col] = pd.to_numeric(behav[col], errors="coerce")
    behav_rows_total = len(behav)
    behav_duplicate_ids = (
        behav["ID"].value_counts(dropna=True).loc[lambda x: x > 1].index.tolist()
    )
    behav_dedup = behav.groupby("ID", as_index=False).mean(numeric_only=True)

    behav_ids_set = set(behav_dedup["ID"].dropna().astype(int).tolist())
    pred_agg, pred_meta = load_subject_scores(args.pred_file, behav_ids_set)
    subject_offset = int(pred_meta["subject_offset"])
    overlap_no_offset = int(pred_meta["overlap_no_offset"])
    overlap_minus_52 = int(pred_meta["overlap_minus_52"])

    l2_table_path = out_dir / "l2_score.xlsx"
    try:
        pred_agg.to_excel(l2_table_path, index=False)
    except ImportError:
        l2_table_path = out_dir / "l2_score.csv"
        pred_agg.to_csv(l2_table_path, index=False, encoding="utf-8-sig")

    pred_ids = set(pred_agg["subj"].dropna().astype(int).tolist())
    behav_ids = set(behav_dedup["ID"].dropna().astype(int).tolist())
    dropped_from_pred = sorted(pred_ids - behav_ids)
    dropped_from_behav = sorted(behav_ids - pred_ids)

    merged = pred_agg.merge(behav_dedup, left_on="subj", right_on="ID", how="inner")
    if args.ppvt_raw and (merged["PPVT Raw"].isna().any() or len(merged) != 54):
        raise ValueError("PPVT-raw revision requires nonmissing raw scores for all 54 participants.")
    merged_path = behavior_out_dir / "subj_l2_score_merged_behav.csv"
    merged.to_csv(merged_path, index=False, encoding="utf-8-sig")

    numeric_cols = [c for c in merged.columns if c not in ["subj", "ID"]]
    for col in numeric_cols:
        merged[col] = pd.to_numeric(merged[col], errors="coerce")

    data = merged[numeric_cols].copy()
    rename_map = load_variable_rename_map(args.rename_table, sheet_name=args.rename_sheet)
    data.columns = apply_label_mapping(data.columns.tolist(), rename_map)
    numeric_cols = data.columns.tolist()

    n_cols = len(numeric_cols)
    r_mat = np.full((n_cols, n_cols), np.nan, dtype=float)
    p_mat = np.full((n_cols, n_cols), np.nan, dtype=float)
    for i in range(n_cols):
        for j in range(i, n_cols):
            pair = data[[numeric_cols[i], numeric_cols[j]]].dropna()
            if len(pair) < 3:
                continue
            r_val, p_val = stats.pearsonr(pair.iloc[:, 0], pair.iloc[:, 1])
            r_mat[i, j] = r_val
            r_mat[j, i] = r_val
            p_mat[i, j] = p_val
            p_mat[j, i] = p_val

    corr_df = pd.DataFrame(r_mat, index=numeric_cols, columns=numeric_cols)
    p_unc_df = pd.DataFrame(p_mat, index=numeric_cols, columns=numeric_cols)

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
    p_fdr_df = pd.DataFrame(p_fdr_mat, index=numeric_cols, columns=numeric_cols)

    corr_path = behavior_out_dir / "l2_behav_pearson_corr.csv"
    p_unc_path = behavior_out_dir / "l2_behav_pearson_p_uncorrected.csv"
    p_fdr_path = behavior_out_dir / "l2_behav_pearson_p_fdr.csv"
    corr_df.to_csv(corr_path, encoding="utf-8-sig")
    p_unc_df.to_csv(p_unc_path, encoding="utf-8-sig")
    p_fdr_df.to_csv(p_fdr_path, encoding="utf-8-sig")

    def build_sig_annot(p_df: pd.DataFrame) -> pd.DataFrame:
        annot = corr_df.copy().astype(object)
        for i in range(n_cols):
            for j in range(n_cols):
                if i <= j:
                    annot.iat[i, j] = ""
                    continue
                p_val = p_df.iat[i, j]
                r_val = corr_df.iat[i, j]
                if pd.isna(p_val) or pd.isna(r_val):
                    annot.iat[i, j] = ""
                elif p_val < 0.001:
                    annot.iat[i, j] = f"{r_val:.2f}***"
                elif p_val < 0.01:
                    annot.iat[i, j] = f"{r_val:.2f}**"
                elif p_val < 0.05:
                    annot.iat[i, j] = f"{r_val:.2f}*"
                else:
                    annot.iat[i, j] = f"{r_val:.2f}"
        return annot

    def draw_heatmap(p_df: pd.DataFrame, title: str, footnote: str, out_name: str) -> Path:
        mask = np.triu(np.ones_like(corr_df, dtype=bool))
        plt.figure(figsize=(9.2, 7.8))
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
            annot_kws={"fontsize": 8, "color": "#222222"},
            square=True,
        )
        cbar = ax.collections[0].colorbar
        if cbar is not None:
            cbar.ax.tick_params(labelsize=10)
            cbar.set_label("Pearson r", fontsize=11)
        annot = build_sig_annot(p_df)
        for i in range(n_cols):
            for j in range(n_cols):
                label = annot.iat[i, j]
                if label:
                    r_val = corr_df.iat[i, j]
                    text_color = "white" if abs(r_val) >= 0.58 else "#222222"
                    ax.text(j + 0.5, i + 0.5, label, ha="center", va="center", fontsize=8, color=text_color)
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
        ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
        plt.title(title, fontsize=16)
        plt.tight_layout()
        out_path = behavior_out_dir / out_name
        plt.savefig(out_path, dpi=300)
        plt.close()
        return out_path

    heatmap_path = draw_heatmap(
        p_fdr_df,
        "PRP Score and Behavioral Correlations",
        "* pFDR < 0.05, ** pFDR < 0.01, *** pFDR < 0.001",
        "l2_behav_pearson_heatmap_fdr.png",
    )
    heatmap_unc_path = draw_heatmap(
        p_unc_df,
        "PRP Score and Behavioral Correlations",
        "* p < 0.05, ** p < 0.01, *** p < 0.001",
        "l2_behav_pearson_heatmap_uncorrected.png",
    )
    heatmap_nofdr_path = draw_heatmap(
        p_unc_df,
        "PRP Score and Behavioral Correlations",
        "* p < 0.05, ** p < 0.01, *** p < 0.001",
        "l2_behav_pearson_heatmap_nofdr.png",
    )

    analysis_report_path = behavior_out_dir / "analysis_report.md"
    analysis_report_path.write_text(
        "\n".join(build_analysis_report(corr_df, p_unc_df, p_fdr_df, len(merged), args.rename_table))
        + "\n",
        encoding="utf-8",
    )

    summary_lines = [
        "# PRP Score Behavior Correlation",
        "",
        f"- Prediction source: {args.pred_file.as_posix()}",
        f"- Behavior source: {args.behav_file.as_posix()}",
        f"- Vocabulary source: {'PPVT-4 raw score (not age-normed)' if args.ppvt_raw else 'legacy PPVT Normed'}",
        f"- Rename table: {args.rename_table.as_posix()}",
        f"- Subject offset used: {subject_offset}",
        f"- Overlap without offset: {overlap_no_offset}",
        f"- Overlap with minus-52 offset: {overlap_minus_52}",
        f"- Participants after subject aggregation: {len(pred_agg)}",
        f"- Participants after merge with behavior: {len(merged)}",
        f"- PRP score table: {l2_table_path.as_posix()}",
        f"- Behavior output directory: {behavior_out_dir.as_posix()}",
    ]
    (out_dir / "analysis_summary.md").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    report_lines = [
        f"pred_file={args.pred_file}",
        f"behav_file={args.behav_file}",
        f"pred_rows_total={pred_meta['pred_rows_total']}",
        f"pred_rows_valid={pred_meta['pred_rows_valid']}",
        f"subject_offset_used={subject_offset}",
        f"overlap_no_offset={overlap_no_offset}",
        f"overlap_minus_52={overlap_minus_52}",
        f"subj_count_after_agg={len(pred_agg)}",
        f"behav_rows_total={behav_rows_total}",
        f"behav_unique_id_rows_after_aggregate={len(behav_dedup)}",
        f"behav_duplicate_ids_aggregated={sorted([int(x) for x in behav_duplicate_ids])}",
        f"merged_rows={len(merged)}",
        f"dropped_from_pred_not_in_behav={dropped_from_pred}",
        f"dropped_from_behav_not_in_pred={dropped_from_behav}",
        f"output_l2_table={l2_table_path}",
        f"output_merged_table={merged_path}",
        f"output_corr_csv={corr_path}",
        f"output_p_uncorrected_csv={p_unc_path}",
        f"output_p_fdr_csv={p_fdr_path}",
        f"output_heatmap_fdr={heatmap_path}",
        f"output_heatmap_uncorrected={heatmap_unc_path}",
        f"output_heatmap_nofdr={heatmap_nofdr_path}",
        f"analysis_report={analysis_report_path}",
    ]
    report_path = behavior_out_dir / "l2_behav_merge_report.txt"
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    print("\n".join(report_lines))


if __name__ == "__main__":
    main()
