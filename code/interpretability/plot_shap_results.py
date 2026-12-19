from __future__ import annotations

import argparse
import re
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from feature_naming import display_feature_name


TIME_PREFIX_RE = re.compile(r"^t\d+[_| ]+")
META_FEATURES = {
    "subj",
    "text_id",
    "sn",
    "wn",
    "gender",
    "lang1sum",
    "age",
    "trial_index",
    "trialindex",
}
EXCLUDED_EYE_FEATURES = {"trial_index", "trial_ia_count", "trialiacount", "count_regress_out"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create cleaner SHAP plots from exported CSV files.")
    parser.add_argument(
        "--input",
        default="analysis/results/shap/shap_feature_importance.csv",
        help="Path to shap_feature_importance.csv",
    )
    parser.add_argument(
        "--all-values",
        default="analysis/results/shap/shap_all_values.csv",
        help="Path to shap_all_values.csv",
    )
    parser.add_argument(
        "--output-dir",
        default="analysis/plots",
        help="Directory to save generated plots",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=12,
        help="Number of top aggregated features to show",
    )
    parser.add_argument(
        "--keep-meta",
        action="store_true",
        help="Keep metadata-like features such as subj/text_id/gender",
    )
    return parser.parse_args()


def strip_time_prefix(name: str) -> str:
    cleaned = name.replace("|", "_").replace(" ", "")
    return TIME_PREFIX_RE.sub("", cleaned)


def to_display_name(name: str) -> str:
    return display_feature_name(name)


def wrap_label(name: str, width: int = 28) -> str:
    if len(name) <= width:
        return name
    return "\n".join(textwrap.wrap(name, width=width, break_long_words=False))


def load_feature_importance(path: Path, keep_meta: bool) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["base_feature"] = df["feature"].astype(str).map(strip_time_prefix)
    df = df[~df["base_feature"].str.lower().isin(EXCLUDED_EYE_FEATURES)].copy()
    if not keep_meta:
        df = df[~df["base_feature"].str.lower().isin(META_FEATURES)].copy()
    df["display_name"] = df["base_feature"].map(to_display_name)
    return df


def aggregate_importance(df: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        df.groupby(["base_feature", "display_name"], as_index=False)
        .agg(
            mean_importance=("mean_importance", "sum"),
            mean_importance_avg=("mean_importance", "mean"),
            std_importance=("std_importance", "mean"),
            time_steps=("feature", "count"),
        )
        .sort_values("mean_importance", ascending=False)
    )
    grouped["rank"] = range(1, len(grouped) + 1)
    return grouped


def load_all_values(path: Path, keep_meta: bool) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["base_feature"] = df["feature"].astype(str).map(strip_time_prefix)
    df = df[~df["base_feature"].str.lower().isin(EXCLUDED_EYE_FEATURES)].copy()
    if not keep_meta:
        df = df[~df["base_feature"].str.lower().isin(META_FEATURES)].copy()
    return df


def plot_summary(agg_df: pd.DataFrame, out_path: Path, top_n: int) -> None:
    top = agg_df.head(top_n).sort_values("mean_importance", ascending=True)
    top = top.copy()
    top["mean_importance_scaled"] = top["mean_importance"] * 1000.0
    wrapped_labels = [wrap_label(name, width=30) for name in top["display_name"]]
    max_label_len = max((len(name) for name in top["display_name"]), default=20)
    fig_width = max(12, min(18, 9 + max_label_len * 0.12))
    fig_height = max(6, 0.62 * len(top) + 1.8)

    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    sns.barplot(
        data=top,
        x="mean_importance_scaled",
        y="display_name",
        color="#4C72B0",
        edgecolor="white",
        linewidth=0.6,
        ax=ax,
    )
    ax.set_yticklabels(wrapped_labels)
    ax.tick_params(axis="y", labelsize=8, pad=4)
    plt.title("Aggregated SHAP Importance of Eye-Tracking Features", fontsize=11, pad=10)
    plt.xlabel("Sum of Mean |SHAP| Across Time Steps (x1e-3)")
    plt.ylabel("")
    plt.subplots_adjust(left=min(0.55, max(0.28, 0.16 + max_label_len * 0.008)), right=0.97, top=0.9, bottom=0.12)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_time_heatmap(raw_df: pd.DataFrame, out_path: Path, top_features: list[str]) -> None:
    heatmap_df = raw_df.copy()
    heatmap_df["time_step"] = (
        heatmap_df["feature"].astype(str).str.extract(r"^(t\d+)")[0].fillna("t1")
    )
    heatmap_df["base_feature"] = heatmap_df["feature"].astype(str).map(strip_time_prefix)
    heatmap_df = heatmap_df[heatmap_df["base_feature"].isin(top_features)].copy()

    pivot = (
        heatmap_df.groupby(["base_feature", "time_step"], as_index=False)["mean_importance"]
        .sum()
        .pivot(index="base_feature", columns="time_step", values="mean_importance")
        .fillna(0.0)
    )

    if pivot.empty:
        return

    ordered_rows = [f for f in top_features if f in pivot.index]
    ordered_cols = sorted(
        pivot.columns,
        key=lambda x: int(x[1:]) if x.startswith("t") and x[1:].isdigit() else x,
    )
    pivot = pivot.loc[ordered_rows, ordered_cols]
    pivot.index = [to_display_name(i) for i in pivot.index]

    plt.figure(figsize=(12, max(4, 0.5 * len(pivot.index) + 1.5)))
    sns.heatmap(pivot, cmap="YlGnBu", linewidths=0.3)
    plt.title("SHAP Importance by Time Step", fontsize=11, pad=10)
    plt.xlabel("Time Step")
    plt.ylabel("")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_distribution(all_values_df: pd.DataFrame, out_path: Path, top_features: list[str]) -> None:
    data = all_values_df[all_values_df["base_feature"].isin(top_features)].copy()
    if data.empty:
        return
    data["display_name"] = data["base_feature"].map(to_display_name)
    display_order = [to_display_name(x) for x in top_features]
    wrapped_labels = [wrap_label(name, width=30) for name in display_order]
    max_label_len = max((len(name) for name in display_order), default=20)
    fig_width = max(12, min(18, 9 + max_label_len * 0.12))
    fig_height = max(6, 0.62 * len(display_order) + 1.8)

    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    sns.boxplot(
        data=data,
        x="shap_value",
        y="display_name",
        order=display_order,
        orient="h",
        showfliers=False,
        color="#6baed6",
        ax=ax,
    )
    ax.set_yticklabels(wrapped_labels)
    ax.tick_params(axis="y", labelsize=8, pad=4)
    plt.title("SHAP Value Distribution of Top Features", fontsize=11, pad=10)
    plt.xlabel("SHAP Value")
    plt.ylabel("")
    plt.subplots_adjust(left=min(0.55, max(0.28, 0.16 + max_label_len * 0.008)), right=0.97, top=0.9, bottom=0.12)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def main() -> int:
    args = parse_args()
    input_path = Path(args.input)
    all_values_path = Path(args.all_values)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="whitegrid", context="paper")
    plt.rcParams.update(
        {
            "font.size": 8,
            "axes.titlesize": 9,
            "axes.labelsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "figure.titlesize": 11,
        }
    )

    raw_importance = load_feature_importance(input_path, keep_meta=args.keep_meta)
    aggregated = aggregate_importance(raw_importance)
    aggregated.to_csv(output_dir / "shap_feature_importance_aggregated.csv", index=False)

    top_features = aggregated.head(args.top_n)["base_feature"].tolist()

    plot_summary(aggregated, output_dir / "shap_top_features_aggregated.png", args.top_n)
    plot_time_heatmap(raw_importance, output_dir / "shap_time_heatmap.png", top_features)

    if all_values_path.exists():
        all_values_df = load_all_values(all_values_path, keep_meta=args.keep_meta)
        plot_distribution(all_values_df, output_dir / "shap_top_feature_distribution.png", top_features)

    print(f"Saved plots to: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
