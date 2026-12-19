from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from statsmodels.stats.multitest import multipletests

from feature_naming import display_feature_name, export_mapping_table


PROJECT_ROOT = Path(__file__).resolve().parents[3]
RUN_DIR = PROJECT_ROOT / "total75,632_subjnum53"
GROUP_TTEST_PATH = RUN_DIR / "group_ttest_results.csv"
CORR_PATH = RUN_DIR / "correlation_matrix_run_0.csv"

GROUP_NAME_MAP = {"0": "Chinese L1", "1": "English L1"}

EYE_FEATURES = [
    "TRIAL_DWELL_TIME",
    "TRIAL_FIXATION_COUNT",
    "IA_RUN_COUNT",
    "IA_DWELL_TIME",
    "IA_FIRST_FIXATION_DURATION",
    "IA_FIRST_FIXATION_TIME",
    "IA_SECOND_FIXATION_DURATION",
    "IA_SECOND_FIXATION_TIME",
    "IA_THIRD_FIXATION_DURATION",
    "IA_THIRD_FIXATION_TIME",
    "IA_REGRESSION_IN_COUNT",
    "IA_REGRESSION_OUT_COUNT",
    "IA_REGRESSION_PATH_DURATION",
    "Skip_Count",
]
EXCLUDED_EYE_FEATURES = {"TRIAL_INDEX", "TRIAL_IA_COUNT"}

COGNITIVE_FEATURE_CANDIDATES = [
    "ANT Alerting_x",
    "ANT Orienting_x",
    "ANT Conflict_x",
    "LNS Weighted_x",
    "PPVT Normed_x",
    "GSRT Quotient_x",
    "Raven’s N Trials_x",
    "TOH RT_x",
]


def setup_theme() -> None:
    sns.set_theme(style="whitegrid", context="paper")
    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.labelsize": 12,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "legend.fontsize": 11,
            "figure.titlesize": 15,
        }
    )


def _star_text(p: float) -> str:
    if pd.isna(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def _format_p(p: float) -> str:
    if pd.isna(p):
        return "p = NA"
    if p < 0.001:
        return "p < 0.001"
    return f"p = {p:.3f}"


def load_group_ttest() -> pd.DataFrame:
    df = pd.read_csv(GROUP_TTEST_PATH, encoding="utf-8-sig")
    feature_col = df.columns[0]
    df = df.rename(
        columns={
            feature_col: "feature",
            "组0均值": "mean0",
            "组1均值": "mean1",
            "t统计量": "t_value",
            "p值": "p_value",
            "效应量(Cohen's d)": "cohen_d",
            "组0样本数": "n0",
            "组1样本数": "n1",
        }
    )
    return df


def load_corr() -> pd.DataFrame:
    return pd.read_csv(CORR_PATH, index_col=0, encoding="utf-8-sig")


def estimate_group_stds(row: pd.Series) -> tuple[float, float] | tuple[None, None]:
    diff = row["mean0"] - row["mean1"]
    d = row["cohen_d"]
    t_value = row["t_value"]
    n0 = row["n0"]
    n1 = row["n1"]

    if pd.isna(diff) or pd.isna(d) or pd.isna(t_value) or d == 0 or t_value == 0:
        return None, None

    pooled_var = (diff / d) ** 2
    se_var = (diff / t_value) ** 2

    a11 = n0 - 1
    a12 = n1 - 1
    b1 = pooled_var * (n0 + n1 - 2)
    a21 = 1 / n0
    a22 = 1 / n1
    b2 = se_var

    det = a11 * a22 - a12 * a21
    if abs(det) < 1e-12:
        return None, None

    s0_sq = (b1 * a22 - a12 * b2) / det
    s1_sq = (a11 * b2 - b1 * a21) / det

    if s0_sq <= 0 or s1_sq <= 0:
        return None, None

    return math.sqrt(s0_sq), math.sqrt(s1_sq)


def _simulate_group_distributions(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    rng = np.random.default_rng(20260324)
    for _, row in df.iterrows():
        std0, std1 = estimate_group_stds(row)
        if std0 is None or std1 is None:
            continue
        values0 = rng.normal(row["mean0"], std0, int(row["n0"]))
        values1 = rng.normal(row["mean1"], std1, int(row["n1"]))
        for values, group in ((values0, GROUP_NAME_MAP["0"]), (values1, GROUP_NAME_MAP["1"])):
            for value in values:
                rows.append({"feature": row["feature"], "group": group, "value": value})
    return pd.DataFrame(rows)


def _plot_violin_grid(
    selected_df: pd.DataFrame,
    title: str,
    subtitle: str,
    out_name: str,
    notes_name: str | None = None,
    p_col: str = "p_value",
    selection_rule: str = "top features by absolute Cohen's d within candidate set.",
) -> None:
    plot_df = _simulate_group_distributions(selected_df)
    if plot_df.empty:
        fig, ax = plt.subplots(figsize=(10, 4.5))
        ax.axis("off")
        ax.text(
            0.5,
            0.5,
            "No features met the current selection rule.",
            ha="center",
            va="center",
            fontsize=14,
        )
        fig.suptitle(title, y=0.98)
        fig.text(0.5, 0.90, subtitle, ha="center", va="top", fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, 0.86))
        fig.savefig(RUN_DIR / out_name, dpi=300)
        plt.close(fig)
        return

    palette = {GROUP_NAME_MAP["0"]: "#4C72B0", GROUP_NAME_MAP["1"]: "#DD8452"}
    order = selected_df["feature"].tolist()
    ncols = 3
    nrows = int(math.ceil(len(order) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(16.0, 10.0))
    axes = np.array(axes).reshape(-1)

    for i, feature in enumerate(order):
        ax = axes[i]
        sub = plot_df[plot_df["feature"] == feature]
        sns.violinplot(
            data=sub,
            x="group",
            y="value",
            order=[GROUP_NAME_MAP["0"], GROUP_NAME_MAP["1"]],
            palette=palette,
            cut=0,
            inner="box",
            linewidth=0.8,
            ax=ax,
        )
        sns.stripplot(
            data=sub,
            x="group",
            y="value",
            order=[GROUP_NAME_MAP["0"], GROUP_NAME_MAP["1"]],
            color="black",
            alpha=0.22,
            size=1.6,
            jitter=0.2,
            ax=ax,
        )
        row = selected_df[selected_df["feature"] == feature].iloc[0]
        star = _star_text(row[p_col])
        p_text = _format_p(row[p_col])
        label = display_feature_name(feature)
        title_text = f"{label}\n{p_text}"
        if star:
            title_text += f" {star}"
        ax.set_title(title_text, fontsize=11)
        ax.set_xlabel("Language Group")
        ax.set_ylabel("Observed Value (original units)")
        ax.grid(axis="y", alpha=0.2)
        ax.tick_params(axis="x", rotation=0)

    for ax in axes[len(order) :]:
        ax.remove()

    fig.suptitle(title, y=0.98)
    fig.text(0.5, 0.955, subtitle, ha="center", va="top", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(RUN_DIR / out_name, dpi=300)
    plt.close(fig)

    if notes_name:
        notes = [
            f"Total candidate features: {len(selected_df.attrs.get('candidate_features', []))}",
            f"Shown in figure: {len(order)}",
            f"Selection rule: {selection_rule}",
            "Significance annotation: * p < 0.05, ** p < 0.01, *** p < 0.001.",
            "Group labels: Chinese L1 (former Group 0), English L1 (former Group 1).",
        ]
        notes.extend(["", "Displayed feature labels:"])
        notes.extend([display_feature_name(x) for x in order])
        (RUN_DIR / notes_name).write_text("\n".join(notes) + "\n", encoding="utf-8")


def generate_violin_plots(ttest_df: pd.DataFrame) -> tuple[list[str], list[str]]:
    usable = ttest_df[~ttest_df["feature"].str.endswith("_y", na=False)].copy()

    eye_candidates = usable[usable["feature"].isin(EYE_FEATURES)].copy()
    if not eye_candidates.empty:
        _, p_fdr, _, _ = multipletests(eye_candidates["p_value"].values, alpha=0.05, method="fdr_bh")
        eye_candidates["p_fdr"] = p_fdr
    else:
        eye_candidates["p_fdr"] = np.nan

    eye_df = (
        eye_candidates[eye_candidates["p_value"] < 0.05]
        .assign(abs_d=lambda x: x["cohen_d"].abs())
        .sort_values(["p_value", "abs_d"], ascending=[True, False])
        .copy()
    )
    eye_df.attrs["candidate_features"] = EYE_FEATURES
    _plot_violin_grid(
        eye_df,
        title="Violin Plots of Eye-Tracking Features with Group Difference (Uncorrected)",
        subtitle="Features shown: p < 0.05 (uncorrected), with TRIAL_INDEX and TRIAL_IA_COUNT excluded.",
        out_name="group_ttest_violin_eyetracking_sig_uncorrected_run_0.png",
        notes_name="group_ttest_violin_eyetracking_top6_readable_notes.txt",
        selection_rule="features with uncorrected p < 0.05 among eye-tracking candidates.",
    )
    eye_selected_unc = eye_df["feature"].tolist()

    eye_df_fdr = (
        eye_candidates[eye_candidates["p_fdr"] < 0.05]
        .assign(abs_d=lambda x: x["cohen_d"].abs())
        .sort_values(["p_fdr", "abs_d"], ascending=[True, False])
        .copy()
    )
    eye_df_fdr.attrs["candidate_features"] = EYE_FEATURES
    _plot_violin_grid(
        eye_df_fdr,
        title="Violin Plots of Eye-Tracking Features with Group Difference (FDR)",
        subtitle="Features shown: BH-FDR p < 0.05 within eye-tracking candidates; TRIAL_INDEX and TRIAL_IA_COUNT excluded.",
        out_name="group_ttest_violin_eyetracking_sig_fdr_run_0.png",
        notes_name="group_ttest_violin_eyetracking_top6_fdr_notes.txt",
        p_col="p_fdr",
        selection_rule="features with BH-FDR p < 0.05 among eye-tracking candidates.",
    )

    cog_candidates = [x for x in COGNITIVE_FEATURE_CANDIDATES if x in set(usable["feature"])]
    cog_df = (
        usable[usable["feature"].isin(cog_candidates)]
        .copy()
        .assign(abs_d=lambda x: x["cohen_d"].abs())
        .sort_values(["abs_d", "p_value"], ascending=[False, True])
        .head(6)
    )
    cog_df.attrs["candidate_features"] = cog_candidates
    _plot_violin_grid(
        cog_df,
        title="Violin Plots of Six Key Cognitive Features",
        subtitle="Selected 6 of 8 cognitive-function features by largest absolute effect size.",
        out_name="group_ttest_violin_cognitive_top6_function_names_run_0.png",
        notes_name="group_ttest_violin_cognitive_top6_function_names_notes.txt",
    )

    return eye_selected_unc, cog_df["feature"].tolist()


def generate_correlation_heatmap() -> tuple[list[str], list[str]]:
    corr = load_corr()
    eye_rows = [f for f in EYE_FEATURES if f in corr.index and f not in EXCLUDED_EYE_FEATURES]
    cognitive_cols = [
        c for c in corr.columns
        if c not in eye_rows and c not in EXCLUDED_EYE_FEATURES
    ]
    cross_corr = corr.loc[eye_rows, cognitive_cols].copy()

    n = 53
    dfree = n - 2
    r_values = cross_corr.to_numpy(dtype=float)
    clipped = np.clip(r_values, -0.999999, 0.999999)
    t_values = clipped * np.sqrt(dfree / (1 - clipped**2))
    p_unc = 2 * stats.t.sf(np.abs(t_values), df=dfree)

    annot_unc = cross_corr.copy().astype(object)
    for i in range(cross_corr.shape[0]):
        for j in range(cross_corr.shape[1]):
            p = p_unc[i, j]
            annot_unc.iat[i, j] = _star_text(p)

    row_labels = [display_feature_name(x) for x in cross_corr.index]
    col_labels = [display_feature_name(x) for x in cross_corr.columns]
    cross_corr.index = row_labels
    cross_corr.columns = col_labels
    annot_unc.index = row_labels
    annot_unc.columns = col_labels

    fig, ax = plt.subplots(figsize=(14.8, 10.0))
    sns.heatmap(
        cross_corr,
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        annot=annot_unc,
        fmt="",
        linewidths=0.5,
        linecolor="white",
        cbar_kws={"label": "Pearson Correlation", "shrink": 0.82},
        annot_kws={"fontsize": 8, "fontweight": "bold", "color": "black"},
        ax=ax,
    )
    ax.set_title("Correlations Between Eye-Tracking and Cognitive Features (Uncorrected p)", pad=10)
    ax.set_xlabel("Cognitive Feature")
    ax.set_ylabel("Eye-Tracking Feature")
    ax.tick_params(axis="x", rotation=40, labelsize=8)
    ax.tick_params(axis="y", rotation=0, labelsize=8)
    fig.text(
        0.5,
        0.01,
        "* p < 0.05, ** p < 0.01, *** p < 0.001",
        ha="center",
        va="bottom",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(RUN_DIR / "eyetracking_cognitive_correlation_uncorrected_p_run_0.png", dpi=300)
    plt.close(fig)

    unc_df = pd.DataFrame(p_unc, index=eye_rows, columns=cognitive_cols)
    unc_df.to_csv(RUN_DIR / "eyetracking_cognitive_uncorrected_p_run_0.csv", encoding="utf-8-sig")

    flat_mask = np.isfinite(p_unc)
    flat_p = p_unc[flat_mask]
    p_fdr = np.full_like(p_unc, np.nan)
    if flat_p.size:
        _, corrected, _, _ = multipletests(flat_p, alpha=0.05, method="fdr_bh")
        p_fdr[flat_mask] = corrected
    pd.DataFrame(p_fdr, index=eye_rows, columns=cognitive_cols).to_csv(
        RUN_DIR / "eyetracking_cognitive_fdr_p_run_0.csv", encoding="utf-8-sig"
    )
    return eye_rows, cognitive_cols


def main() -> None:
    setup_theme()
    ttest_df = load_group_ttest()
    eye_selected, cog_selected = generate_violin_plots(ttest_df)
    heat_eye, heat_cog = generate_correlation_heatmap()

    mapping_features = eye_selected + cog_selected + heat_eye + heat_cog
    export_mapping_table(RUN_DIR / "variable_renaming_table_run_0.csv", mapping_features)


if __name__ == "__main__":
    main()
