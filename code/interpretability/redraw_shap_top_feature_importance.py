"""
Redraw a SHAP top feature importance figure from raw shap_all_values.csv.

By default this script:
  - removes *_missing features
  - keeps the top non-missing features by mean |SHAP|
  - saves a single bar chart PNG
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


DEFAULT_FEATURES = [
    "TRIAL_FIXATION_COUNT",
    "TRIAL_DWELL_TIME",
    "Skip_Count",
    "Count_Regress_Out",
]

DISPLAY_NAMES = {
    "TRIAL_DWELL_TIME": "sentence level Duration",
    "TRIAL_FIXATION_COUNT": "sentence level Fixation Count",
    "Skip_Count": "Skip Count",
    "Count_Regress_Out": "Count Regress Out",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Redraw top SHAP feature importance from shap_all_values.csv.")
    parser.add_argument("shap_dir", type=Path, help="Directory containing shap_all_values.csv")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output PNG path. Defaults to <parent shap dir>/shap_summary_all_runs.png",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    shap_dir = args.shap_dir.resolve()
    shap_csv = shap_dir / "shap_all_values.csv"
    if not shap_csv.exists():
        raise FileNotFoundError(f"Missing file: {shap_csv}")

    df = pd.read_csv(shap_csv)
    df["shap_value"] = pd.to_numeric(df["shap_value"], errors="coerce")
    df = df.dropna(subset=["shap_value"]).copy()
    df = df[~df["feature"].astype(str).str.endswith("_missing")].copy()
    df = df[df["feature"].isin(DEFAULT_FEATURES)].copy()
    if df.empty:
        raise ValueError("No valid non-missing SHAP rows found for the requested features.")

    feature_summary = (
        df.groupby("feature", dropna=False)
        .agg(
            mean_importance=("shap_value", lambda s: s.abs().mean()),
            std_importance=("shap_value", lambda s: s.abs().std()),
            mean_shap=("shap_value", "mean"),
            min_shap=("shap_value", "min"),
            max_shap=("shap_value", "max"),
            sample_count=("shap_value", "count"),
        )
        .reset_index()
    )
    feature_summary["display_name"] = feature_summary["feature"].map(DISPLAY_NAMES).fillna(feature_summary["feature"])
    feature_summary = feature_summary.sort_values("mean_importance", ascending=False).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    bars = ax.barh(
        feature_summary["display_name"][::-1],
        feature_summary["mean_importance"][::-1],
        color="#0B3C5D",
        alpha=0.95,
    )
    ax.set_xlabel("Mean |SHAP value|")
    ax.set_ylabel("Feature")
    ax.set_title("Top Feature Importance Across All Runs")
    ax.grid(axis="x", linestyle="--", alpha=0.3)

    plt.tight_layout()

    out_path = args.output
    if out_path is None:
        out_path = shap_dir.parent / "shap_summary_all_runs.png"
    out_path = out_path.resolve()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    summary_path = shap_dir / "shap_feature_importance_top4_nonmissing.csv"
    feature_summary.to_csv(summary_path, index=False, encoding="utf-8-sig")

    print(f"Saved filtered feature plot -> {out_path}")
    print(f"Saved filtered feature summary -> {summary_path}")


if __name__ == "__main__":
    main()
