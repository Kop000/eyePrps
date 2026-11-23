import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MERGED_PATH = os.path.join(
    BASE_DIR, "correct_analysis", "results", "lable_relate", "merged_l2_gsrt_subject_level.tsv"
)
LHQ_LABEL_PATH = os.path.join(BASE_DIR, "correct_analysis", "data", "aggregate", "lhq_labels.csv")
BEHAV_PATH = os.path.join(BASE_DIR, "analysis", "data", "L2behav_sort.xlsx")
OUT_DIR = os.path.join(
    BASE_DIR, "correct_analysis", "results", "lable_relate", "new_label_screening"
)


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def to_binary(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def update_lhq_labels_gsrt_binary(lhq_label_path: str, behav_path: str) -> float:
    """
    Update GSRT Quotient in lhq_labels.csv from L2behav_sort.xlsx and binarize by median.
    Binary rule: GSRT >= median -> 1, else 0.
    """
    labels = pd.read_csv(lhq_label_path)
    behav = pd.read_excel(behav_path, usecols=["ID", "GSRT Quotient"])

    labels["OpenNeuroID"] = pd.to_numeric(labels["OpenNeuroID"], errors="coerce")
    behav["ID"] = pd.to_numeric(behav["ID"], errors="coerce")
    behav["GSRT Quotient"] = pd.to_numeric(behav["GSRT Quotient"], errors="coerce")

    # One row per ID for stable merge.
    behav_by_id = behav.groupby("ID", as_index=False)["GSRT Quotient"].mean()
    merged = labels.merge(
        behav_by_id.rename(columns={"ID": "OpenNeuroID"}),
        on="OpenNeuroID",
        how="left",
        suffixes=("", "_from_behav"),
    )

    gsrt = pd.to_numeric(merged["GSRT Quotient_from_behav"], errors="coerce")
    threshold = float(gsrt.median())
    merged["GSRT Quotient"] = np.where(gsrt.notna(), (gsrt >= threshold).astype(int), np.nan)
    merged = merged.drop(columns=["GSRT Quotient_from_behav"])
    merged.to_csv(lhq_label_path, index=False, encoding="utf-8-sig")
    return threshold


def add_gsrt_label(df: pd.DataFrame) -> Tuple[pd.DataFrame, float]:
    gsrt = pd.to_numeric(df["GSRT_Quotient"], errors="coerce")
    thr = float(gsrt.median())
    # Use >= median as positive class, aligned with current label scripts
    df["label_gsrt_median"] = np.where(gsrt.notna(), (gsrt >= thr).astype(float), np.nan)
    df["label_gsrt_median_threshold"] = thr
    return df, thr


def eval_auc(sub: pd.DataFrame, label_col: str, score_col: str) -> Dict:
    d = sub[[label_col, score_col]].dropna().copy()
    if len(d) < 6:
        return {"usable": False, "reason": "n_lt_6"}
    vals = sorted(d[label_col].unique().tolist())
    if len(vals) != 2:
        return {"usable": False, "reason": f"non_binary_{len(vals)}"}

    y = d[label_col].astype(int)
    score = d[score_col].astype(float)
    auc = float(roc_auc_score(y, score))
    auc_flip = float(roc_auc_score(1 - y, score))
    auc_best = max(auc, auc_flip)

    vc = y.value_counts()
    major = int(vc.max())
    minor = int(vc.min())
    ratio = (minor / major) if major else np.nan
    return {
        "usable": True,
        "auc": auc_best,
        "n": int(len(d)),
        "minor_n": minor,
        "major_n": major,
        "ratio_minor_major": ratio,
    }


def tail_subset(df: pd.DataFrame, score_col: str, p: float) -> pd.DataFrame:
    x = df.dropna(subset=[score_col]).copy()
    if p <= 0:
        return x
    lo, hi = x[score_col].quantile([p, 1 - p])
    return x[(x[score_col] <= lo) | (x[score_col] >= hi)].copy()


def scan_label(
    df: pd.DataFrame,
    label_col: str,
    score_col: str,
    p_grid: List[float],
) -> pd.DataFrame:
    rows = []
    base = df.dropna(subset=[label_col, score_col]).copy()
    for p in p_grid:
        kept = tail_subset(base, score_col, p)
        r = eval_auc(kept, label_col, score_col)
        rows.append(
            {
                "label_col": label_col,
                "score_col": score_col,
                "tail_pct_each_side": float(p),
                "kept_ratio": len(kept) / len(base) if len(base) else np.nan,
                "usable": r.get("usable", False),
                "auc": r.get("auc", np.nan),
                "n": r.get("n", 0),
                "minor_n": r.get("minor_n", 0),
                "major_n": r.get("major_n", 0),
                "ratio_minor_major": r.get("ratio_minor_major", np.nan),
                "reason": r.get("reason", ""),
            }
        )
    return pd.DataFrame(rows)


def pick_min(rows: pd.DataFrame, auc_thr: float) -> pd.Series:
    ok = rows[(rows["usable"] == True) & (rows["auc"] >= auc_thr)].copy()
    if ok.empty:
        return pd.Series(
            {
                "found": False,
                "tail_pct_each_side": np.nan,
                "n": 0,
                "auc": np.nan,
                "minor_n": 0,
                "major_n": 0,
                "ratio_minor_major": np.nan,
            }
        )
    best = ok.sort_values(["tail_pct_each_side", "n"], ascending=[True, False]).iloc[0]
    return pd.Series(
        {
            "found": True,
            "tail_pct_each_side": float(best["tail_pct_each_side"]),
            "n": int(best["n"]),
            "auc": float(best["auc"]),
            "minor_n": int(best["minor_n"]),
            "major_n": int(best["major_n"]),
            "ratio_minor_major": float(best["ratio_minor_major"]),
        }
    )


def main() -> None:
    ensure_dir(OUT_DIR)
    gsrt_binary_threshold = update_lhq_labels_gsrt_binary(LHQ_LABEL_PATH, BEHAV_PATH)

    merged = pd.read_csv(MERGED_PATH, sep="\t")
    labels = pd.read_csv(LHQ_LABEL_PATH)
    labels["OpenNeuroID"] = pd.to_numeric(labels["OpenNeuroID"], errors="coerce")

    keep_cols = [
        "OpenNeuroID",
        "label_l2dom",
        "label_l2pro_relax",
        "label_l2dom_threshold",
        "label_l2pro_relax_threshold",
    ]
    labels = labels[keep_cols].copy()
    merged2 = merged.merge(labels, on="OpenNeuroID", how="left")
    merged2["label_l2dom"] = to_binary(merged2["label_l2dom"])
    merged2["label_l2pro_relax"] = to_binary(merged2["label_l2pro_relax"])
    merged2, gsrt_thr = add_gsrt_label(merged2)
    merged2.to_csv(os.path.join(OUT_DIR, "merged_with_new_labels.tsv"), sep="\t", index=False, encoding="utf-8-sig")

    label_to_score = {
        "label_l2pro_relax": "Proficiency_L2_relaxed",
        "label_l2dom": "Dominance_L2_relaxed",
        "label_gsrt_median": "GSRT_Quotient",
    }
    p_grid = [round(x, 2) for x in np.arange(0.00, 0.401, 0.01).tolist()]

    all_scan = []
    summary = []
    for label_col, score_col in label_to_score.items():
        scan = scan_label(merged2, label_col, score_col, p_grid)
        all_scan.append(scan)
        s65 = pick_min(scan, 0.65)
        s70 = pick_min(scan, 0.70)
        base = scan.loc[scan["tail_pct_each_side"] == 0].iloc[0]
        summary.append(
            {
                "label_col": label_col,
                "source_score": score_col,
                "threshold_value": float(merged2[f"{label_col}_threshold"].dropna().iloc[0])
                if f"{label_col}_threshold" in merged2.columns
                else (gsrt_thr if label_col == "label_gsrt_median" else np.nan),
                "base_n": int(base["n"]),
                "base_auc": float(base["auc"]) if pd.notna(base["auc"]) else np.nan,
                "base_minor_n": int(base["minor_n"]),
                "base_major_n": int(base["major_n"]),
                "base_ratio_minor_major": float(base["ratio_minor_major"]),
                "min_tail_for_auc65": s65["tail_pct_each_side"] if bool(s65["found"]) else np.nan,
                "n_at_auc65": int(s65["n"]) if bool(s65["found"]) else 0,
                "auc_at_auc65": float(s65["auc"]) if bool(s65["found"]) else np.nan,
                "ratio_at_auc65": float(s65["ratio_minor_major"]) if bool(s65["found"]) else np.nan,
                "min_tail_for_auc70": s70["tail_pct_each_side"] if bool(s70["found"]) else np.nan,
                "n_at_auc70": int(s70["n"]) if bool(s70["found"]) else 0,
                "auc_at_auc70": float(s70["auc"]) if bool(s70["found"]) else np.nan,
                "ratio_at_auc70": float(s70["ratio_minor_major"]) if bool(s70["found"]) else np.nan,
            }
        )

    scan_df = pd.concat(all_scan, ignore_index=True)
    scan_df.to_csv(os.path.join(OUT_DIR, "new_label_tail_scan.tsv"), sep="\t", index=False, encoding="utf-8-sig")
    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(os.path.join(OUT_DIR, "new_label_summary.tsv"), sep="\t", index=False, encoding="utf-8-sig")

    # Practical trainability judgement
    # Rule: AUC>=0.65, n>=30, minor/major>=0.67
    trainability = []
    for _, row in summary_df.iterrows():
        trainable = (
            pd.notna(row["auc_at_auc65"])
            and row["auc_at_auc65"] >= 0.65
            and row["n_at_auc65"] >= 30
            and row["ratio_at_auc65"] >= 0.67
        )
        trainability.append(
            {
                "label_col": row["label_col"],
                "source_score": row["source_score"],
                "trainable_by_auc65_n30_balanced067": bool(trainable),
                "recommended_tail_pct_each_side": float(row["min_tail_for_auc65"])
                if pd.notna(row["min_tail_for_auc65"])
                else np.nan,
                "recommended_n": int(row["n_at_auc65"]) if pd.notna(row["n_at_auc65"]) else 0,
            }
        )
    trainability_df = pd.DataFrame(trainability)
    trainability_df.to_csv(
        os.path.join(OUT_DIR, "new_label_trainability.tsv"), sep="\t", index=False, encoding="utf-8-sig"
    )

    # Export kept subject tables (using min tail for AUC>=0.65)
    exported = []
    for _, row in summary_df.iterrows():
        label_col = row["label_col"]
        score_col = row["source_score"]
        if pd.isna(row["min_tail_for_auc65"]):
            continue
        p = float(row["min_tail_for_auc65"])
        base = merged2.dropna(subset=[label_col, score_col]).copy()
        kept = tail_subset(base, score_col, p)
        kept = kept[
            [
                "subj",
                "Participant ID",
                "OpenNeuroID",
                label_col,
                "Proficiency_L2_relaxed",
                "Dominance_L2_relaxed",
                "GSRT_Quotient",
            ]
        ].copy()
        kept = kept.rename(columns={label_col: "label_value"})
        kept = kept.sort_values(["label_value", "subj"])
        fname = f"kept__{label_col}__tail{int(round(p*100))}pct_each_side__n{len(kept)}.tsv"
        out_path = os.path.join(OUT_DIR, fname)
        kept.to_csv(out_path, sep="\t", index=False, encoding="utf-8-sig")
        exported.append(
            {
                "label_col": label_col,
                "tail_pct_each_side": p,
                "n": len(kept),
                "output_file": out_path,
            }
        )
    pd.DataFrame(exported).to_csv(
        os.path.join(OUT_DIR, "exported_kept_tables.tsv"), sep="\t", index=False, encoding="utf-8-sig"
    )

    # Traceability artifact: record the exact GSRT binarization used for lhq_labels.csv.
    pd.DataFrame(
        [{"source_file": BEHAV_PATH, "label_file": LHQ_LABEL_PATH, "gsrt_binary_threshold": gsrt_binary_threshold}]
    ).to_csv(
        os.path.join(OUT_DIR, "gsrt_binarization_trace.tsv"),
        sep="\t",
        index=False,
        encoding="utf-8-sig",
    )

    print("Saved new label screening outputs to:", OUT_DIR)
    print(summary_df.to_string(index=False))
    print(trainability_df.to_string(index=False))


if __name__ == "__main__":
    main()
