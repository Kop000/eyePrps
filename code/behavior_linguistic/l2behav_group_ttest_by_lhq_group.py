from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import ttest_ind
from statsmodels.stats.multitest import multipletests


LANG_COL = "11.1 [Rating for current ability] Language 1"
GROUP0_NAME = "Chinese"
GROUP1_NAME = "English"


def p_to_stars(p: float) -> str:
    if pd.isna(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def cohens_d(g0: np.ndarray, g1: np.ndarray) -> float:
    if len(g0) < 2 or len(g1) < 2:
        return np.nan
    s0 = np.var(g0, ddof=1)
    s1 = np.var(g1, ddof=1)
    denom = (len(g0) - 1) + (len(g1) - 1)
    if denom <= 0:
        return np.nan
    pooled = math.sqrt(((len(g0) - 1) * s0 + (len(g1) - 1) * s1) / denom)
    if pooled == 0:
        return np.nan
    return (np.mean(g0) - np.mean(g1)) / pooled


def load_group_map(lhq_path: Path) -> pd.DataFrame:
    lhq = pd.read_csv(lhq_path, sep="\t")
    subset = lhq[["OpenNeuroID", LANG_COL]].copy()
    subset["ID"] = pd.to_numeric(subset["OpenNeuroID"], errors="coerce")

    def to_group(v: object) -> float:
        s = str(v)
        if "Chinese" in s:
            return 0.0
        if "English" in s:
            return 1.0
        return np.nan

    subset["group"] = subset[LANG_COL].map(to_group)
    subset = subset.dropna(subset=["ID", "group"])
    subset["ID"] = subset["ID"].astype(int)
    subset["group"] = subset["group"].astype(int)
    return subset[["ID", LANG_COL, "group"]].drop_duplicates("ID")


def prepare_behavior(behav_path: Path, group_map: pd.DataFrame, row_start_1based: int | None) -> tuple[pd.DataFrame, list[str]]:
    beh = pd.read_excel(behav_path)
    if row_start_1based is not None and row_start_1based > 1:
        beh = beh.iloc[row_start_1based - 1 :].copy()

    beh_num = beh.groupby("ID", as_index=False).mean(numeric_only=True)
    merged = beh_num.merge(group_map, on="ID", how="inner")

    keep = []
    log_rows = []
    for c in merged.columns:
        reason = "kept"
        ok = True
        if c in {"ID", "Age", "Gender"}:
            ok = False
            reason = "excluded_explicit"
        elif c in {"group", LANG_COL}:
            ok = False
            reason = "group_meta"
        elif "raw" in c.lower():
            ok = False
            reason = "excluded_raw"
        elif not pd.api.types.is_numeric_dtype(merged[c]):
            ok = False
            reason = "non_numeric"
        if ok:
            keep.append(c)
        log_rows.append({"column": c, "kept": ok, "reason": reason, "dtype": str(merged[c].dtype)})

    out = merged[["ID", "group", LANG_COL] + keep].copy()
    return out, keep, pd.DataFrame(log_rows)


def apply_outlier_processing(
    df: pd.DataFrame,
    features: list[str],
    method: str,
    iqr_k: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    work = df.copy()
    logs = []
    if method == "none":
        return work, pd.DataFrame(logs)

    for f in features:
        vals = pd.to_numeric(work[f], errors="coerce")
        valid = vals.dropna()
        if len(valid) < 4:
            logs.append(
                {
                    "Feature": f,
                    "method": method,
                    "n_valid_before": int(len(valid)),
                    "n_outlier_detected": 0,
                    "lower_bound": np.nan,
                    "upper_bound": np.nan,
                    "replacement_value": np.nan,
                    "note": "skip_too_few_values",
                }
            )
            continue

        q1 = valid.quantile(0.25)
        q3 = valid.quantile(0.75)
        iqr = q3 - q1
        low = q1 - iqr_k * iqr
        high = q3 + iqr_k * iqr
        outlier_mask = vals.notna() & ((vals < low) | (vals > high))
        n_out = int(outlier_mask.sum())

        if method == "iqr_drop":
            work.loc[outlier_mask, f] = np.nan
            repl = np.nan
        elif method == "iqr_median":
            repl = float(valid.median())
            work.loc[outlier_mask, f] = repl
        else:
            raise ValueError(f"Unknown outlier method: {method}")

        logs.append(
            {
                "Feature": f,
                "method": method,
                "n_valid_before": int(len(valid)),
                "n_outlier_detected": n_out,
                "lower_bound": float(low),
                "upper_bound": float(high),
                "replacement_value": repl,
                "note": "",
            }
        )

    return work, pd.DataFrame(logs)


def run_tests(df: pd.DataFrame, features: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for f in features:
        sub = df[["group", f]].dropna()
        g0 = sub[sub["group"] == 0][f].to_numpy(dtype=float)
        g1 = sub[sub["group"] == 1][f].to_numpy(dtype=float)
        if len(g0) < 2 or len(g1) < 2:
            t, p, d = np.nan, np.nan, np.nan
        else:
            t, p = ttest_ind(g0, g1, equal_var=False, nan_policy="omit")
            d = cohens_d(g0, g1)
        rows.append(
            {
                "Feature": f,
                "Mean (group0)": np.nanmean(g0) if len(g0) else np.nan,
                "Mean (group1)": np.nanmean(g1) if len(g1) else np.nan,
                "t": t,
                "p": p,
                "Cohen's d": d,
                "n0": len(g0),
                "n1": len(g1),
                "p_sig": p_to_stars(p),
            }
        )
    unc = pd.DataFrame(rows).sort_values("p", na_position="last").reset_index(drop=True)
    fdr = unc.copy()
    valid = fdr["p"].notna()
    pvals = fdr.loc[valid, "p"].to_numpy()
    p_fdr = np.full(len(fdr), np.nan)
    if len(pvals):
        _, corrected, _, _ = multipletests(pvals, alpha=0.05, method="fdr_bh")
        p_fdr[np.where(valid)[0]] = corrected
    fdr["p_fdr"] = p_fdr
    fdr["p_fdr_sig"] = fdr["p_fdr"].map(p_to_stars)
    return unc, fdr


def violin_plot(df: pd.DataFrame, unc: pd.DataFrame, out_path: Path) -> None:
    long = df.melt(id_vars=["ID", "group"], value_vars=unc["Feature"].tolist(), var_name="Feature", value_name="Value").dropna()
    long["Group"] = long["group"].map({0: "Chinese (0)", 1: "English (1)"})
    order = unc["Feature"].tolist()
    ncols = 4
    nrows = int(math.ceil(len(order) / ncols))
    sns.set_theme(style="whitegrid", context="paper")
    fig, axes = plt.subplots(nrows, ncols, figsize=(18, max(8, nrows * 3.8)))
    axes = np.array(axes).reshape(-1)
    palette = {"Chinese (0)": "#4C72B0", "English (1)": "#DD8452"}
    for i, f in enumerate(order):
        ax = axes[i]
        sub = long[long["Feature"] == f]
        sns.violinplot(data=sub, x="Group", y="Value", order=["Chinese (0)", "English (1)"], inner="box", cut=0, palette=palette, ax=ax)
        sns.stripplot(data=sub, x="Group", y="Value", order=["Chinese (0)", "English (1)"], color="black", alpha=0.35, size=2, jitter=0.18, ax=ax)
        r = unc[unc["Feature"] == f].iloc[0]
        ptxt = "p < 0.001" if pd.notna(r["p"]) and r["p"] < 0.001 else f"p = {r['p']:.3f}" if pd.notna(r["p"]) else "p = NA"
        ax.set_title(f"{f}\n{ptxt} {r['p_sig']}".strip(), fontsize=9.5)
        ax.set_xlabel("Group")
        ax.set_ylabel("Score")
    for ax in axes[len(order) :]:
        ax.remove()
    fig.suptitle("Group Comparison on Cognitive Features (Violin + Dots)", y=0.995, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--behav-path", default="analysis/data/L2behav_sort.xlsx")
    parser.add_argument("--lhq-path", default="analysis/data/L2_Adults_LHQ.tsv")
    parser.add_argument("--out-dir", default="analysis/results/l2_lhq/groupttest/group_behav")
    parser.add_argument("--behav-row-start", type=int, default=None, help="1-based row start for behavior table.")
    parser.add_argument(
        "--outlier-method",
        choices=["none", "iqr_median", "iqr_drop"],
        default="none",
        help="Outlier handling on analyzed features.",
    )
    parser.add_argument(
        "--iqr-k",
        type=float,
        default=3.0,
        help="IQR multiplier for outlier detection.",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    group_map = load_group_map(Path(args.lhq_path))
    group_map.to_csv(out_dir / "group_mapping_from_lhq.csv", index=False, encoding="utf-8-sig")

    pre, features, log_df = prepare_behavior(Path(args.behav_path), group_map, args.behav_row_start)
    pre, outlier_log = apply_outlier_processing(pre, features, method=args.outlier_method, iqr_k=args.iqr_k)
    pre.to_csv(out_dir / "preprocessed_behavior_with_group.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame({"feature": features}).to_csv(out_dir / "analyzed_feature_list.csv", index=False, encoding="utf-8-sig")
    log_df.to_csv(out_dir / "feature_selection_log.csv", index=False, encoding="utf-8-sig")
    outlier_log.to_csv(out_dir / "outlier_processing_log.csv", index=False, encoding="utf-8-sig")

    missing_rows = []
    for f in features:
        missing_rows.append(
            {
                "Feature": f,
                "n_total": len(pre),
                "n_missing": int(pre[f].isna().sum()),
                "n_non_missing": int(pre[f].notna().sum()),
                "n0_non_missing": int(pre[pre["group"] == 0][f].notna().sum()),
                "n1_non_missing": int(pre[pre["group"] == 1][f].notna().sum()),
            }
        )
    pd.DataFrame(missing_rows).to_csv(out_dir / "missingness_summary.csv", index=False, encoding="utf-8-sig")

    unc, fdr = run_tests(pre, features)
    unc.to_csv(out_dir / "group_ttest_uncorrected.csv", index=False, encoding="utf-8-sig")
    fdr.to_csv(out_dir / "group_ttest_fdr.csv", index=False, encoding="utf-8-sig")
    violin_plot(pre, unc, out_dir / "group_ttest_violin_with_dots.png")

    lines = [
        "# Analysis Report",
        f"- behavior_file: {args.behav_path}",
        f"- lhq_file: {args.lhq_path}",
        f"- behav_row_start(1-based): {args.behav_row_start}",
        f"- outlier_method: {args.outlier_method}",
        f"- iqr_k: {args.iqr_k}",
        "- group rule: Chinese->0, English->1 from LHQ 11.1",
        "- excluded features: ID, Age, Gender, *Raw*",
        f"- analyzed feature count: {len(features)}",
        f"- uncorrected significant (p<0.05): {int((unc['p']<0.05).sum())}",
        f"- fdr significant (p_fdr<0.05): {int((fdr['p_fdr']<0.05).sum())}",
        "",
        "Outlier summary:",
        outlier_log[["Feature", "n_outlier_detected"]].sort_values("n_outlier_detected", ascending=False).head(10).to_string(index=False)
        if not outlier_log.empty
        else "no outlier processing",
        "",
        "Top by p:",
        unc.head(10).to_string(index=False),
    ]
    (out_dir / "analysis_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved outputs to: {out_dir.as_posix()}")


if __name__ == "__main__":
    main()
