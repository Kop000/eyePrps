"""
Build LHQ label table for training.
Outputs: correct_analysis/results/aggregate/lhq_labels.csv
"""

from pathlib import Path
import pandas as pd
import numpy as np

RAW_CSV = Path("correct_analysis/data/L2_Adults_LHQComplete.csv")
RAW_AGG = Path("correct_analysis/results/aggregate/raw_aggregate_scores.tsv")
RAW_AGG_ALT = Path("correct_analysis/results/aggregate/raw_aggregate_scores_new.tsv")
RELAXED = Path("correct_analysis/results/aggregate/raw_aggregate_scores_relaxed.tsv")
RELAXED_ALT = Path("correct_analysis/results/aggregate/raw_aggregate_scores_relaxed_new.tsv")
OUT_CSV = Path("correct_analysis/results/aggregate/lhq_labels.csv")


def norm_lang(val):
    s = str(val).strip().lower()
    if s == "" or s == "nan":
        return None
    if "chinese" in s or "mandarin" in s:
        return "chinese"
    if "english" in s:
        return "english"
    return None


def main():
    if not RAW_CSV.exists():
        raise FileNotFoundError(f"Missing raw CSV: {RAW_CSV}")
    raw = pd.read_csv(RAW_CSV, sep=",", dtype=str)

    # 11.1 LSRW average (raw)
    lsrw_cols = [
        "11.1 Listening (7-point Likert scale from [very poor] to [native-like])",
        "11.1 Speaking (7-point Likert scale from [very poor] to [native-like])",
        "11.1 Reading (7-point Likert scale from [very poor] to [native-like])",
        "11.1 Writing (7-point Likert scale from [very poor] to [native-like])",
    ]
    lsrw = raw[lsrw_cols].apply(pd.to_numeric, errors="coerce")
    lsrw_avg = lsrw.mean(axis=1, skipna=True)
    lsrw_all_nan = lsrw.isna().all(axis=1)
    lsrw_avg = lsrw_avg.where(~lsrw_all_nan, np.nan)

    labels = pd.DataFrame()
    labels["OpenNeuroID"] = raw["OpenNeuroID"]

    # 11.1 language label (english=1, chinese=0)
    lang11 = raw["11.1 [Rating for current ability] Language 1"].apply(norm_lang)
    label_11 = lang11.map({"english": 1, "chinese": 0})

    # label_11raw_ge5/ge6:
    # keep english-labeled subjects only if 11.1 LSRW avg >= threshold
    labels["label_11raw_ge5"] = label_11.copy()
    labels["label_11raw_ge6"] = label_11.copy()
    labels.loc[(label_11 == 1) & (lsrw_avg < 5), "label_11raw_ge5"] = np.nan
    labels.loc[(label_11 == 1) & (lsrw_avg < 6), "label_11raw_ge6"] = np.nan

    # fixed 11.1 language label (if missing but LSRW present -> Chinese)
    lang11_fixed = lang11.copy()
    lang11_fixed = lang11_fixed.where(~(lang11_fixed.isna() & ~lsrw_all_nan), "chinese")
    labels["lang11_label_fixed"] = lang11_fixed.map({"chinese": 0, "english": 1})

    # label_11pro from raw aggregate (Proficiency_L1 scaled 0-1)
    agg = None
    for p in [RAW_AGG, RAW_AGG_ALT]:
        if p.exists():
            agg = pd.read_csv(p, sep="\t", dtype=str)
            break
    if agg is not None and "Proficiency_L1" in agg.columns:
        prof = pd.to_numeric(agg["Proficiency_L1"], errors="coerce")
        labels["label_11pro_ge5"] = label_11.copy()
        labels["label_11pro_ge6"] = label_11.copy()
        labels.loc[(label_11 == 1) & (prof < (5/7)), "label_11pro_ge5"] = np.nan
        labels.loc[(label_11 == 1) & (prof < (6/7)), "label_11pro_ge6"] = np.nan

    # label_l2dom from relaxed L2 dominance (median split)
    rel = None
    for p in [RELAXED, RELAXED_ALT]:
        if p.exists():
            rel = pd.read_csv(p, sep="\t", dtype=str)
            break
    if rel is not None and "Dominance_L2_relaxed" in rel.columns:
        l2dom = pd.to_numeric(rel["Dominance_L2_relaxed"], errors="coerce")
        thr = l2dom.median()
        labels["label_l2dom"] = np.where(l2dom.notna(), (l2dom >= thr).astype(int), np.nan)
        labels["label_l2dom_threshold"] = thr

    # label_l2pro_relax from relaxed L2 proficiency (median split)
    if rel is not None and "Proficiency_L2_relaxed" in rel.columns:
        l2pro = pd.to_numeric(rel["Proficiency_L2_relaxed"], errors="coerce")
        thr = l2pro.median()
        labels["label_l2pro_relax"] = np.where(l2pro.notna(), (l2pro >= thr).astype(int), np.nan)
        labels["label_l2pro_relax_threshold"] = thr

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    try:
        labels.to_csv(OUT_CSV, index=False)
        print(f"Saved label table -> {OUT_CSV}")
    except PermissionError:
        alt = OUT_CSV.with_name("lhq_labels_new.csv")
        labels.to_csv(alt, index=False)
        print(f"Saved label table -> {alt} (original locked)")


if __name__ == "__main__":
    main()
