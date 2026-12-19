"""
Aggregate SHAP exports by text, sentence, and subject dimensions.

Input:
  - shap_all_values.csv
  - optional shap_feature_importance.csv for feature display names

Outputs in the same SHAP directory:
  - shap_text_importance.csv
  - shap_text_feature_contribution.csv
  - shap_sentence_aggregated_importance.csv
  - shap_sentence_feature_contribution.csv
  - shap_subject_importance.csv
  - shap_subject_feature_contribution.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


SUMMARY_SPECS = {
    "text": ["text_id"],
    "sentence": ["text_id", "sentence_id"],
    "subject": ["subject"],
}

OUTPUT_NAMES = {
    "text": (
        "shap_text_importance.csv",
        "shap_text_feature_contribution.csv",
    ),
    "sentence": (
        "shap_sentence_aggregated_importance.csv",
        "shap_sentence_feature_contribution.csv",
    ),
    "subject": (
        "shap_subject_importance.csv",
        "shap_subject_feature_contribution.csv",
    ),
}

TOP_OUTPUT_NAMES = {
    "text": "shap_text_top_positive_negative.csv",
    "sentence": "shap_sentence_top_positive_negative.csv",
    "subject": "shap_subject_top_positive_negative.csv",
}


def plot_dimension_summary(summary: pd.DataFrame, dimension: str, shap_dir: Path) -> None:
    if summary.empty:
        return

    label_cols = {
        "text": ["text_id"],
        "sentence": ["text_id", "sentence_id"],
        "subject": ["subject"],
    }[dimension]

    plot_df = summary.copy()
    plot_df["label"] = plot_df[label_cols].astype(str).agg("-".join, axis=1)

    if dimension == "sentence":
        plot_df["label"] = plot_df.apply(
            lambda row: f"text{int(row['text_id'])}_sent{int(row['sentence_id'])}",
            axis=1,
        )
    elif dimension == "text":
        plot_df["label"] = plot_df["text_id"].apply(lambda v: f"text{int(v)}")
    elif dimension == "subject":
        plot_df["label"] = plot_df["subject"].apply(lambda v: f"subj{int(v) - 52}")

    top_abs = plot_df.sort_values("mean_abs_shap", ascending=False).head(15).copy()
    top_signed = plot_df.reindex(plot_df["mean_shap"].abs().sort_values(ascending=False).index).head(15).copy()

    fig, axes = plt.subplots(2, 1, figsize=(12, 10), constrained_layout=True)

    axes[0].barh(top_abs["label"][::-1], top_abs["mean_abs_shap"][::-1], color="#2A6F97")
    axes[0].set_title(f"{dimension.title()} SHAP Mean |Contribution| Top 15")
    axes[0].set_xlabel("mean_abs_shap")

    signed_colors = ["#C84C31" if v < 0 else "#3D9970" for v in top_signed["mean_shap"][::-1]]
    axes[1].barh(top_signed["label"][::-1], top_signed["mean_shap"][::-1], color=signed_colors)
    axes[1].axvline(0, color="black", linewidth=0.8)
    axes[1].set_title(f"{dimension.title()} SHAP Signed Contribution Top 15 by |mean_shap|")
    axes[1].set_xlabel("mean_shap")

    out_path = shap_dir / f"shap_{dimension}_importance.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {dimension} plot -> {out_path}")


def save_top_positive_negative(summary: pd.DataFrame, dimension: str, shap_dir: Path) -> None:
    if summary.empty:
        return

    top_pos = summary.sort_values("mean_shap", ascending=False).head(10).copy()
    top_pos.insert(0, "direction", "positive")

    top_neg = summary.sort_values("mean_shap", ascending=True).head(10).copy()
    top_neg.insert(0, "direction", "negative")

    top_df = pd.concat([top_pos, top_neg], ignore_index=True)
    out_path = shap_dir / TOP_OUTPUT_NAMES[dimension]
    top_df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"Saved {dimension} top positive/negative -> {out_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate SHAP by text, sentence, and subject.")
    parser.add_argument(
        "shap_dir",
        type=Path,
        help="Directory containing shap_all_values.csv",
    )
    return parser.parse_args()


def load_feature_display_names(shap_dir: Path) -> dict[str, str]:
    feature_path = shap_dir / "shap_feature_importance.csv"
    if not feature_path.exists():
        return {}

    feature_df = pd.read_csv(feature_path)
    if "feature" not in feature_df.columns or "display_name" not in feature_df.columns:
        return {}

    feature_df = feature_df[["feature", "display_name"]].dropna().drop_duplicates(subset=["feature"])
    return dict(zip(feature_df["feature"], feature_df["display_name"]))


def load_shap_values(shap_dir: Path) -> pd.DataFrame:
    shap_path = shap_dir / "shap_all_values.csv"
    if not shap_path.exists():
        raise FileNotFoundError(f"Missing SHAP values file: {shap_path}")

    df = pd.read_csv(shap_path)
    required = {
        "result_index",
        "sample_index",
        "subject",
        "text_id",
        "sentence_id",
        "dataset_sentence_index",
        "feature",
        "shap_value",
        "date",
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"shap_all_values.csv missing required columns: {missing}")

    for col in ["result_index", "sample_index", "subject", "text_id", "sentence_id", "dataset_sentence_index"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["shap_value"] = pd.to_numeric(df["shap_value"], errors="coerce")
    df = df.dropna(subset=["shap_value"]).copy()
    df["abs_shap_value"] = df["shap_value"].abs()
    return df


def aggregate_dimension(
    df: pd.DataFrame,
    group_cols: list[str],
    feature_names: dict[str, str],
    dimension: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    sample_cols = ["result_index", "sample_index", "date", *group_cols]
    sample_level = (
        df.groupby(sample_cols, dropna=False)
        .agg(
            sum_abs_shap=("abs_shap_value", "sum"),
            mean_abs_shap=("abs_shap_value", "mean"),
            sum_shap=("shap_value", "sum"),
            mean_shap=("shap_value", "mean"),
            feature_count=("feature", "nunique"),
            shap_row_count=("feature", "size"),
        )
        .reset_index()
    )

    summary = (
        sample_level.groupby(group_cols, dropna=False)
        .agg(
            sample_count=("sample_index", "count"),
            run_count=("result_index", "nunique"),
            date_count=("date", "nunique"),
            sum_abs_shap=("sum_abs_shap", "sum"),
            mean_abs_shap=("sum_abs_shap", "mean"),
            std_abs_shap=("sum_abs_shap", "std"),
            sum_shap=("sum_shap", "sum"),
            mean_shap=("sum_shap", "mean"),
            std_shap=("sum_shap", "std"),
            feature_count=("feature_count", "max"),
        )
        .reset_index()
    )
    summary["importance_rank_abs"] = summary["mean_abs_shap"].rank(method="dense", ascending=False).astype(int)
    summary["importance_rank_signed_desc"] = summary["mean_shap"].rank(method="dense", ascending=False).astype(int)

    if dimension == "sentence":
        sentence_meta = (
            df.groupby(group_cols, dropna=False)
            .agg(
                dataset_sentence_index_min=("dataset_sentence_index", "min"),
                dataset_sentence_index_max=("dataset_sentence_index", "max"),
                dataset_sentence_index_nunique=("dataset_sentence_index", "nunique"),
            )
            .reset_index()
        )
        summary = summary.merge(sentence_meta, on=group_cols, how="left")

    summary = summary.sort_values(["importance_rank_abs", *group_cols], kind="stable").reset_index(drop=True)

    feature_level = (
        df.groupby([*group_cols, "feature"], dropna=False)
        .agg(
            sample_count=("sample_index", "count"),
            run_count=("result_index", "nunique"),
            sum_abs_shap=("abs_shap_value", "sum"),
            mean_abs_shap=("abs_shap_value", "mean"),
            std_abs_shap=("abs_shap_value", "std"),
            sum_shap=("shap_value", "sum"),
            mean_shap=("shap_value", "mean"),
            std_shap=("shap_value", "std"),
        )
        .reset_index()
    )
    feature_level["display_name"] = feature_level["feature"].map(feature_names).fillna(feature_level["feature"])

    if dimension == "sentence":
        sentence_meta = (
            df.groupby(group_cols, dropna=False)
            .agg(
                dataset_sentence_index_min=("dataset_sentence_index", "min"),
                dataset_sentence_index_max=("dataset_sentence_index", "max"),
                dataset_sentence_index_nunique=("dataset_sentence_index", "nunique"),
            )
            .reset_index()
        )
        feature_level = feature_level.merge(sentence_meta, on=group_cols, how="left")

    feature_level["importance_rank_abs_within_group"] = (
        feature_level.groupby(group_cols, dropna=False)["mean_abs_shap"]
        .rank(method="dense", ascending=False)
        .astype(int)
    )
    feature_level["importance_rank_signed_desc_within_group"] = (
        feature_level.groupby(group_cols, dropna=False)["mean_shap"]
        .rank(method="dense", ascending=False)
        .astype(int)
    )
    feature_level = feature_level.sort_values(
        [*group_cols, "importance_rank_abs_within_group", "feature"],
        kind="stable",
    ).reset_index(drop=True)

    return summary, feature_level


def main() -> None:
    args = parse_args()
    shap_dir = args.shap_dir.resolve()

    if not shap_dir.exists():
        raise FileNotFoundError(f"SHAP directory does not exist: {shap_dir}")

    feature_names = load_feature_display_names(shap_dir)
    df = load_shap_values(shap_dir)

    for dimension, group_cols in SUMMARY_SPECS.items():
        summary, feature_level = aggregate_dimension(df, group_cols, feature_names, dimension)
        summary_name, feature_name = OUTPUT_NAMES[dimension]
        summary_path = shap_dir / summary_name
        feature_path = shap_dir / feature_name
        summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
        feature_level.to_csv(feature_path, index=False, encoding="utf-8-sig")
        print(f"Saved {dimension} summary -> {summary_path}")
        print(f"Saved {dimension} feature contributions -> {feature_path}")
        save_top_positive_negative(summary, dimension, shap_dir)
        plot_dimension_summary(summary, dimension, shap_dir)


if __name__ == "__main__":
    main()
