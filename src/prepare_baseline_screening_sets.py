import os
import re
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
IN_PATH = os.path.join(
    BASE_DIR, "correct_analysis", "results", "lable_relate", "merged_l2_gsrt_subject_level.tsv"
)
OUT_DIR = os.path.join(BASE_DIR, "correct_analysis", "results", "lable_relate", "baseline_sets")


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def sanitize(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(s))


def eval_auc(df: pd.DataFrame, label_col: str, score_col: str) -> Dict:
    sub = df[[label_col, score_col]].dropna().copy()
    if len(sub) < 6:
        return {"usable": False, "reason": "n_lt_6"}
    labels = sub[label_col].astype(str).unique().tolist()
    if len(labels) != 2:
        return {"usable": False, "reason": f"non_binary_{len(labels)}"}

    y0 = (sub[label_col].astype(str) == labels[0]).astype(int)
    y1 = (sub[label_col].astype(str) == labels[1]).astype(int)
    auc0 = roc_auc_score(y0, sub[score_col])
    auc1 = roc_auc_score(y1, sub[score_col])
    if auc0 >= auc1:
        auc = float(auc0)
        pos = labels[0]
    else:
        auc = float(auc1)
        pos = labels[1]

    vc = sub[label_col].astype(str).value_counts()
    major = int(vc.max())
    minor = int(vc.min())
    ratio_minor_major = minor / major if major else np.nan
    return {
        "usable": True,
        "auc": auc,
        "positive_class": pos,
        "n": int(len(sub)),
        "major_n": major,
        "minor_n": minor,
        "ratio_minor_major": ratio_minor_major,
    }


def make_tail_subset(df: pd.DataFrame, score_col: str, p: float) -> pd.DataFrame:
    sub = df.dropna(subset=[score_col]).copy()
    if p <= 0:
        return sub
    lo, hi = sub[score_col].quantile([p, 1 - p])
    return sub[(sub[score_col] <= lo) | (sub[score_col] >= hi)].copy()


def scan(df: pd.DataFrame, label_cols: List[str], score_cols: List[str]) -> pd.DataFrame:
    rows = []
    ps = np.round(np.arange(0.00, 0.401, 0.01), 2)
    for label in label_cols:
        for score in score_cols:
            work = df.dropna(subset=[label, score]).copy()
            for p in ps:
                kept = make_tail_subset(work, score, p)
                r = eval_auc(kept, label, score)
                rows.append(
                    {
                        "label_col": label,
                        "score_col": score,
                        "tail_pct_each_side": float(p),
                        "kept_ratio": len(kept) / len(work) if len(work) else np.nan,
                        "usable": r.get("usable", False),
                        "auc": r.get("auc", np.nan),
                        "n": r.get("n", 0),
                        "major_n": r.get("major_n", 0),
                        "minor_n": r.get("minor_n", 0),
                        "ratio_minor_major": r.get("ratio_minor_major", np.nan),
                        "positive_class": r.get("positive_class", ""),
                        "reason": r.get("reason", ""),
                    }
                )
    return pd.DataFrame(rows)


def pick_min_threshold(scan_df: pd.DataFrame, auc_thr: float) -> pd.DataFrame:
    rows = []
    for (label, score), g in scan_df.groupby(["label_col", "score_col"]):
        ok = g[(g["usable"] == True) & (g["auc"] >= auc_thr)].copy()
        if ok.empty:
            rows.append(
                {
                    "label_col": label,
                    "score_col": score,
                    "auc_threshold": auc_thr,
                    "found": False,
                    "tail_pct_each_side": np.nan,
                    "n": 0,
                    "auc": np.nan,
                    "minor_n": 0,
                    "major_n": 0,
                    "ratio_minor_major": np.nan,
                }
            )
            continue
        best = ok.sort_values(["tail_pct_each_side", "n"], ascending=[True, False]).iloc[0]
        rows.append(
            {
                "label_col": label,
                "score_col": score,
                "auc_threshold": auc_thr,
                "found": True,
                "tail_pct_each_side": float(best["tail_pct_each_side"]),
                "n": int(best["n"]),
                "auc": float(best["auc"]),
                "minor_n": int(best["minor_n"]),
                "major_n": int(best["major_n"]),
                "ratio_minor_major": float(best["ratio_minor_major"]),
            }
        )
    return pd.DataFrame(rows)


def export_kept_tables(df: pd.DataFrame, summary: pd.DataFrame) -> pd.DataFrame:
    exported = []
    for _, row in summary.iterrows():
        if not bool(row["found"]):
            continue
        label = row["label_col"]
        score = row["score_col"]
        p = float(row["tail_pct_each_side"])
        work = df.dropna(subset=[label, score]).copy()
        kept = make_tail_subset(work, score, p)
        kept = kept[["subj", "Participant ID", "OpenNeuroID", "Proficiency_L2_relaxed", "Dominance_L2_relaxed", "GSRT_Quotient", label]].copy()
        kept = kept.rename(columns={label: "label_value"})
        kept = kept.sort_values(["label_value", score, "subj"])

        fname = (
            f"kept_subjects__{sanitize(label)}__{sanitize(score)}__"
            f"tail{int(round(p * 100))}pct_each_side__n{len(kept)}.tsv"
        )
        out_path = os.path.join(OUT_DIR, fname)
        kept.to_csv(out_path, sep="\t", index=False, encoding="utf-8-sig")
        exported.append(
            {
                "label_col": label,
                "score_col": score,
                "tail_pct_each_side": p,
                "n": len(kept),
                "output_file": out_path,
            }
        )
    return pd.DataFrame(exported)


def main() -> None:
    ensure_dir(OUT_DIR)
    df = pd.read_csv(IN_PATH, sep="\t")

    score_cols = ["GSRT_Quotient", "Dominance_L2_relaxed"]
    label_cols = []
    for c in ["group1", "group2", "group3"]:
        if c in df.columns and df[c].dropna().astype(str).nunique() == 2:
            label_cols.append(c)

    scan_df = scan(df, label_cols, score_cols)
    scan_df.to_csv(os.path.join(OUT_DIR, "screening_scan_1pct.tsv"), sep="\t", index=False, encoding="utf-8-sig")

    min60 = pick_min_threshold(scan_df, 0.60)
    min65 = pick_min_threshold(scan_df, 0.65)
    min60.to_csv(os.path.join(OUT_DIR, "min_tail_for_auc60.tsv"), sep="\t", index=False, encoding="utf-8-sig")
    min65.to_csv(os.path.join(OUT_DIR, "min_tail_for_auc65.tsv"), sep="\t", index=False, encoding="utf-8-sig")

    practical = min60[
        (min60["found"] == True)
        & (min60["n"] >= 30)
        & (min60["ratio_minor_major"] >= 0.67)
    ].copy()
    practical.to_csv(
        os.path.join(OUT_DIR, "practical_sets_auc60_n30_balanced067.tsv"),
        sep="\t",
        index=False,
        encoding="utf-8-sig",
    )

    exported_all = export_kept_tables(df, min60)
    exported_practical = export_kept_tables(df, practical) if not practical.empty else pd.DataFrame()
    exported_all.to_csv(os.path.join(OUT_DIR, "exported_files_min_auc60.tsv"), sep="\t", index=False, encoding="utf-8-sig")
    if not exported_practical.empty:
        exported_practical.to_csv(
            os.path.join(OUT_DIR, "exported_files_practical.tsv"),
            sep="\t",
            index=False,
            encoding="utf-8-sig",
        )

    print("Generated baseline screening sets:")
    print(f"- scan: {os.path.join(OUT_DIR, 'screening_scan_1pct.tsv')}")
    print(f"- min AUC>=0.60: {os.path.join(OUT_DIR, 'min_tail_for_auc60.tsv')}")
    print(f"- min AUC>=0.65: {os.path.join(OUT_DIR, 'min_tail_for_auc65.tsv')}")
    print(f"- practical: {os.path.join(OUT_DIR, 'practical_sets_auc60_n30_balanced067.tsv')}")


if __name__ == "__main__":
    main()

