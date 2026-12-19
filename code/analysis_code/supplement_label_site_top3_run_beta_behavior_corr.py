#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Supplement analyses for label/site distribution and top-cluster run beta correlations.

This script does three related jobs:
1. Summarise label_l2pro_relax by collection site.
2. Pick the top cluster-FWE significant clusters from the across-texts SPM table.
3. If first-level run contrast images are available, extract ROI beta values and
   correlate each subject's 5-run mean with cognitive/behavior scores.

The run contrast paths in the manifest may point to the analysis server. In that
case, local execution still writes the label/site and top-cluster summaries, plus
a missing-path table; rerun the same command on the server to complete extraction.
"""

from __future__ import annotations

import argparse
import math
import os
import re
import tempfile
import warnings
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def configure_matplotlib_cache(project_root: Path) -> None:
    if os.environ.get("MPLCONFIGDIR"):
        return
    user = os.environ.get("USER") or os.environ.get("USERNAME") or "user"
    candidates = [
        project_root / ".matplotlib_cache",
        Path.cwd() / ".matplotlib_cache",
        Path(tempfile.gettempdir()) / f"matplotlib-{user}",
    ]
    for candidate in candidates:
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            probe = candidate / ".write_test"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink()
            os.environ["MPLCONFIGDIR"] = str(candidate)
            return
        except OSError:
            continue


configure_matplotlib_cache(PROJECT_ROOT)

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import ndimage, stats


LOCAL_DEFAULT_L2 = (
    PROJECT_ROOT
    / "correct_analysis"
    / "analysis"
    / "results"
    / "label_l2pro_relax"
    / "smooth"
    / "singlemodu-glm-4mm"
    / "L2"
)
LOCAL_DEFAULT_LABELS = PROJECT_ROOT / "correct_analysis" / "data" / "aggregate" / "lhq_labels.csv"
LOCAL_DEFAULT_BEHAVIOR = PROJECT_ROOT / "analysis" / "tmp" / "subj_l2_score_merged_behav.csv"

SERVER_DEFAULT_L2 = Path("data/spm/glm_results_spm8_dwell_smooth4mm/L2")
SERVER_DEFAULT_LABELS = Path("data/L2/lhq_labels.csv")
SERVER_DEFAULT_BEHAVIOR = SERVER_DEFAULT_L2 / "derived_exports" / "subj_l2_score_merged_behav.csv"

DEFAULT_L2 = SERVER_DEFAULT_L2 if SERVER_DEFAULT_L2.exists() else LOCAL_DEFAULT_L2
DEFAULT_LABELS = SERVER_DEFAULT_LABELS if SERVER_DEFAULT_LABELS.exists() else LOCAL_DEFAULT_LABELS
DEFAULT_BEHAVIOR = SERVER_DEFAULT_BEHAVIOR if SERVER_DEFAULT_BEHAVIOR.exists() else LOCAL_DEFAULT_BEHAVIOR
DEFAULT_OUT = DEFAULT_L2 / "derived_exports" / "supplement_label_site_top3_run_beta_behavior_corr"
EXCLUDE_BEHAVIOR_COLUMNS = {"subj", "subject_num", "ID", "Age", "l2_score"}
PRESELECTED_COGNITIVE_COLUMNS = [
    ("GSRT Quotient", "Reading Comprehension"),
    ("PPVT Normed", "Vocabulary Size"),
]
IQR_OUTLIER_MULTIPLIER = 1.5
ROI_DISPLAY_NAMES = {
    "cluster04_Lingual_L": "Left lingual gyrus",
    "cluster03_Postcentral_L": "Left postcentral gyrus",
    "cluster10_Caudate_L_nearby3vox": "Left caudate",
}
PASSAGE_LABELS = [f"Passage {i}" for i in range(1, 6)]
SITE_DISPLAY_NAMES = {
    "Hershey_PA_US": "Hershey, PA",
    "China": "China",
}
LABEL_DISPLAY_NAMES = {
    0: "label 0",
    1: "label 1",
}
FIG_COLORS = {
    "label0": "#8A9694",
    "label1": "#2A9D8F",
    "point": "#2A9D8F",
    "mean": "#111111",
    "fit": "#B22222",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--l2-dir", type=Path, default=DEFAULT_L2)
    parser.add_argument("--labels-csv", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--behavior-csv", type=Path, default=DEFAULT_BEHAVIOR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--top-n", type=int, default=3)
    parser.add_argument(
        "--behavior-columns",
        nargs="*",
        default=None,
        help="Optional behavior columns to correlate. Defaults to reading comprehension and vocabulary size.",
    )
    return parser.parse_args()


def platform_path(path: Path) -> str:
    resolved = path.resolve()
    text = str(resolved)
    if text.startswith("\\\\?\\"):
        return text
    if len(text) >= 245:
        return "\\\\?\\" + text
    return text


def subject_number(value: object) -> int | float:
    match = re.search(r"(\d+)", str(value))
    return int(match.group(1)) if match else np.nan


def safe_name(value: object) -> str:
    text = re.sub(r"[^\w.-]+", "_", str(value)).strip("_")
    return text or "roi"


def stable_seed(value: object) -> int:
    return sum((idx + 1) * ord(char) for idx, char in enumerate(str(value))) % (2**32)


def iqr_keep_mask(frame: pd.DataFrame, columns: list[str], multiplier: float = IQR_OUTLIER_MULTIPLIER) -> pd.Series:
    keep = pd.Series(True, index=frame.index)
    for col in columns:
        values = pd.to_numeric(frame[col], errors="coerce")
        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)
        iqr = q3 - q1
        if not np.isfinite(iqr) or iqr == 0:
            continue
        lower = q1 - multiplier * iqr
        upper = q3 + multiplier * iqr
        keep &= values.between(lower, upper)
    return keep


def apply_publication_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8,
            "axes.titlesize": 9,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "legend.title_fontsize": 7,
            "axes.linewidth": 0.8,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.dpi": 150,
            "savefig.dpi": 300,
        }
    )


def save_publication_figure(fig: plt.Figure, out_base: Path) -> None:
    fig.savefig(platform_path(out_base.with_suffix(".png")), dpi=300, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(platform_path(out_base.with_suffix(".pdf")), bbox_inches="tight", pad_inches=0.08)


def bh_fdr(p_values: pd.Series) -> pd.Series:
    p = pd.to_numeric(p_values, errors="coerce").to_numpy(dtype=float)
    out = np.full_like(p, np.nan, dtype=float)
    valid = np.isfinite(p)
    if not valid.any():
        return pd.Series(out, index=p_values.index)
    pv = p[valid]
    order = np.argsort(pv)
    ranked = pv[order]
    m = len(ranked)
    adjusted = ranked * m / np.arange(1, m + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0, 1)
    valid_indices = np.flatnonzero(valid)
    out[valid_indices[order]] = adjusted
    return pd.Series(out, index=p_values.index)


def summarize_label_by_site(labels_csv: Path, out_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    labels = pd.read_csv(labels_csv)
    required = {"OpenNeuroID", "label_l2pro_relax"}
    missing = required - set(labels.columns)
    if missing:
        raise ValueError(f"Label file missing required columns: {sorted(missing)}")

    df = labels.copy()
    df["subject_num"] = pd.to_numeric(df["OpenNeuroID"], errors="coerce")
    df["collection_site"] = np.where(
        df["subject_num"].between(1, 28),
        "Hershey_PA_US",
        np.where(df["subject_num"].between(29, 56), "China", np.nan),
    )
    df["label_l2pro_relax"] = pd.to_numeric(df["label_l2pro_relax"], errors="coerce")
    df = df.dropna(subset=["subject_num", "collection_site"]).copy()
    df["subject_num"] = df["subject_num"].astype(int)

    status = (
        df.groupby("collection_site")
        .agg(
            n_subjects=("subject_num", "count"),
            n_valid_labels=("label_l2pro_relax", lambda x: int(x.notna().sum())),
            n_missing_labels=("label_l2pro_relax", lambda x: int(x.isna().sum())),
        )
        .reset_index()
    )
    status["missing_subjects"] = status["collection_site"].map(
        lambda site: ";".join(
            f"sub-{int(num):02d}"
            for num in df.loc[df["collection_site"].eq(site) & df["label_l2pro_relax"].isna(), "subject_num"]
        )
    )
    status.to_csv(out_dir / "label_l2pro_relax_by_collection_site_status.csv", index=False, encoding="utf-8-sig")

    df_valid = df.dropna(subset=["label_l2pro_relax"]).copy()
    df_valid["label_l2pro_relax"] = df_valid["label_l2pro_relax"].astype(int)

    counts = (
        df_valid.groupby(["collection_site", "label_l2pro_relax"])
        .size()
        .rename("n")
        .reset_index()
        .sort_values(["collection_site", "label_l2pro_relax"])
    )
    totals = counts.groupby("collection_site")["n"].transform("sum")
    counts["percent_within_site"] = counts["n"] / totals * 100
    counts.to_csv(out_dir / "label_l2pro_relax_by_collection_site_counts.csv", index=False, encoding="utf-8-sig")
    df.to_csv(out_dir / "label_l2pro_relax_with_collection_site.csv", index=False, encoding="utf-8-sig")

    ctab = pd.crosstab(df_valid["collection_site"], df_valid["label_l2pro_relax"]).reindex(
        index=["Hershey_PA_US", "China"], columns=[0, 1], fill_value=0
    )
    chi2, chi_p, chi_dof, _ = stats.chi2_contingency(ctab)
    fisher_odds, fisher_p = stats.fisher_exact(ctab.to_numpy()) if ctab.shape == (2, 2) else (np.nan, np.nan)
    stats_df = pd.DataFrame(
        [
            {
                "test": "chi_square",
                "statistic": chi2,
                "p_value": chi_p,
                "dof": chi_dof,
                "odds_ratio": np.nan,
            },
            {
                "test": "fisher_exact",
                "statistic": np.nan,
                "p_value": fisher_p,
                "dof": np.nan,
                "odds_ratio": fisher_odds,
            },
        ]
    )
    stats_df.to_csv(out_dir / "label_l2pro_relax_by_collection_site_stats.csv", index=False, encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(5.8, 4.0))
    plot_df = counts.pivot(index="collection_site", columns="label_l2pro_relax", values="percent_within_site").fillna(0)
    plot_df = plot_df.reindex(["Hershey_PA_US", "China"])
    plot_df.plot(kind="bar", stacked=True, ax=ax, color=["#7f8c8d", "#2a9d8f"], width=0.65)
    ax.set_ylabel("Percent within site")
    ax.set_xlabel("")
    ax.set_ylim(0, 100)
    ax.set_title("label_l2pro_relax distribution by collection site")
    ax.legend(title="label", frameon=False)
    fig.tight_layout()
    fig.savefig(platform_path(out_dir / "label_l2pro_relax_by_collection_site.png"), dpi=220)
    plt.close(fig)

    apply_publication_style()
    fig, ax = plt.subplots(figsize=(3.35, 2.45))
    plot_df = plot_df.reindex(["Hershey_PA_US", "China"])
    x = np.arange(len(plot_df.index))
    bottom = np.zeros(len(plot_df.index), dtype=float)
    colors = {0: FIG_COLORS["label0"], 1: FIG_COLORS["label1"]}
    for label_value in [0, 1]:
        heights = plot_df[label_value].to_numpy(dtype=float) if label_value in plot_df.columns else np.zeros(len(x))
        ax.bar(
            x,
            heights,
            bottom=bottom,
            width=0.58,
            color=colors[label_value],
            edgecolor="white",
            linewidth=0.7,
            label=LABEL_DISPLAY_NAMES[label_value],
        )
        for i, height in enumerate(heights):
            if height <= 0:
                continue
            count_row = counts.loc[
                counts["collection_site"].eq(plot_df.index[i])
                & counts["label_l2pro_relax"].eq(label_value),
                "n",
            ]
            count = int(count_row.iloc[0]) if not count_row.empty else 0
            ax.text(
                x[i],
                bottom[i] + height / 2,
                f"{count}\n{height:.1f}%",
                ha="center",
                va="center",
                color="white" if label_value == 1 else "#222222",
                fontsize=7,
                linespacing=0.9,
            )
        bottom += heights
    n_labels = []
    for site in plot_df.index:
        row = status.loc[status["collection_site"].eq(site)]
        n_valid = int(row["n_valid_labels"].iloc[0]) if not row.empty else int(counts.loc[counts["collection_site"].eq(site), "n"].sum())
        n_labels.append(f"{SITE_DISPLAY_NAMES.get(site, site)}\n(n={n_valid})")
    ax.set_xticks(x)
    ax.set_xticklabels(n_labels)
    ax.set_ylabel("Participants within site (%)")
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fisher_row = stats_df.loc[stats_df["test"].eq("fisher_exact")]
    fisher_p = float(fisher_row["p_value"].iloc[0]) if not fisher_row.empty else np.nan
    ax.text(
        0.98,
        1.03,
        f"Fisher p = {fisher_p:.3f}",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=7,
    )
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.21), ncol=2, handlelength=1.4)
    save_publication_figure(fig, out_dir / "publication_label_l2pro_relax_by_collection_site")
    plt.close(fig)

    site_sentence = (
        "Subjects sub-01 to sub-28 were Mandarin Chinese native speakers living in the United States "
        "and were collected in Hershey, PA; sub-29 to sub-56 were Mandarin Chinese native speakers "
        "living in China."
    )
    return counts, status, stats_df, site_sentence


def load_peak_table(l2_dir: Path) -> pd.DataFrame:
    table_path = l2_dir / "derived_exports" / "across_texts_tables" / "spm_p001_k0_gui_filtered_clusterFWE05_with_context.csv"
    if not table_path.exists():
        table_path = l2_dir / "derived_exports" / "across_texts_tables" / "spm_p001_k0_gui_filtered_clusterFWE05_simple.csv"
    if not table_path.exists():
        raise FileNotFoundError(f"Missing SPM filtered peak table under {l2_dir}")
    table = pd.read_csv(table_path)
    if "direction" in table.columns:
        table = table.loc[table["direction"].astype(str).eq("positive")].copy()
    if "pass_filter" in table.columns:
        table = table.loc[table["pass_filter"].astype(str).str.upper().eq("TRUE")].copy()
    for col in ["p_cluster_FWEcorr", "t_value", "cluster_k", "cluster_index", "mni_x", "mni_y", "mni_z"]:
        if col in table.columns:
            table[col] = pd.to_numeric(table[col], errors="coerce")
    return table


def select_top_clusters(table: pd.DataFrame, top_n: int, out_dir: Path) -> pd.DataFrame:
    required = {"cluster_index", "brain_region", "t_value", "p_cluster_FWEcorr"}
    missing = required - set(table.columns)
    if missing:
        raise ValueError(f"Peak table missing required columns for top-cluster selection: {sorted(missing)}")
    sig = table.loc[table["p_cluster_FWEcorr"].lt(0.05)].copy()
    if sig.empty:
        raise RuntimeError("No cluster-FWE significant rows found.")

    cluster_rows = []
    for cluster_index, sub in sig.groupby("cluster_index"):
        sub = sub.sort_values(["t_value"], ascending=False)
        rep = sub.iloc[0].copy()
        rep["n_peak_rows_in_cluster"] = len(sub)
        rep["all_peak_regions"] = "; ".join(dict.fromkeys(sub["brain_region"].astype(str).tolist()))
        cluster_rows.append(rep)
    clusters = pd.DataFrame(cluster_rows)
    sort_cols = ["p_cluster_FWEcorr"]
    ascending = [True]
    if "cluster_k" in clusters.columns:
        sort_cols.append("cluster_k")
        ascending.append(False)
    sort_cols.append("t_value")
    ascending.append(False)
    top = clusters.sort_values(sort_cols, ascending=ascending).head(top_n).reset_index(drop=True)
    top["roi_name"] = [
        f"cluster{int(row.cluster_index):02d}_{safe_name(row.brain_region)}" for _, row in top.iterrows()
    ]
    top.to_csv(out_dir / f"top{top_n}_clusterFWE05_clusters.csv", index=False, encoding="utf-8-sig")
    table.loc[table["cluster_index"].isin(top["cluster_index"])].to_csv(
        out_dir / f"top{top_n}_clusterFWE05_all_peak_rows.csv", index=False, encoding="utf-8-sig"
    )
    return top


def find_label_near_peak(labels: np.ndarray, affine: np.ndarray, xyz: np.ndarray, radius: int = 2) -> int:
    ijk = np.round(nib.affines.apply_affine(np.linalg.inv(affine), xyz)).astype(int)
    shape = np.asarray(labels.shape)
    if np.all((ijk >= 0) & (ijk < shape)) and labels[tuple(ijk)] > 0:
        return int(labels[tuple(ijk)])
    best_label = 0
    best_dist = math.inf
    for di in range(-radius, radius + 1):
        for dj in range(-radius, radius + 1):
            for dk in range(-radius, radius + 1):
                cur = ijk + np.array([di, dj, dk])
                if not np.all((cur >= 0) & (cur < shape)):
                    continue
                lab = int(labels[tuple(cur)])
                if lab <= 0:
                    continue
                dist = float(np.linalg.norm(cur - ijk))
                if dist < best_dist:
                    best_label = lab
                    best_dist = dist
    return best_label


def build_cluster_masks(l2_dir: Path, peak_table: pd.DataFrame, top_clusters: pd.DataFrame, out_dir: Path) -> dict[str, nib.Nifti1Image]:
    thresholded_path = l2_dir / "derived_exports" / "across_texts_single" / "spmT_0001_voxel_0p001_unc_thresholded.nii.gz"
    if not thresholded_path.exists():
        raise FileNotFoundError(f"Missing thresholded positive spmT image: {thresholded_path}")
    img = nib.load(platform_path(thresholded_path))
    data = np.asarray(img.get_fdata(), dtype=np.float32)
    labels, _ = ndimage.label(data > 0, structure=np.ones((3, 3, 3), dtype=int))
    masks: dict[str, nib.Nifti1Image] = {}
    summaries = []

    for _, row in top_clusters.iterrows():
        cluster_index = row["cluster_index"]
        roi_name = row["roi_name"]
        peaks = peak_table.loc[peak_table["cluster_index"].eq(cluster_index)].copy()
        component_labels: set[int] = set()
        for _, peak in peaks.iterrows():
            xyz = np.array([peak["mni_x"], peak["mni_y"], peak["mni_z"]], dtype=float)
            label = find_label_near_peak(labels, img.affine, xyz)
            if label > 0:
                component_labels.add(label)
        if not component_labels:
            continue
        roi_data = np.isin(labels, sorted(component_labels)).astype(np.uint8)
        roi_img = nib.Nifti1Image(roi_data, img.affine, img.header)
        roi_img.set_data_dtype(np.uint8)
        mask_path = out_dir / f"{roi_name}_cluster_mask.nii.gz"
        nib.save(roi_img, platform_path(mask_path))
        masks[roi_name] = roi_img
        summaries.append(
            {
                "roi_name": roi_name,
                "cluster_index": cluster_index,
                "component_labels": ";".join(map(str, sorted(component_labels))),
                "mask_voxels": int(roi_data.sum()),
                "mask_path": str(mask_path),
            }
        )

    pd.DataFrame(summaries).to_csv(out_dir / "roi_mask_summary.csv", index=False, encoding="utf-8-sig")
    if not masks:
        raise RuntimeError("Could not map selected peak coordinates to thresholded connected components.")
    return masks


def extract_image_mean(image_path: Path, mask_img: nib.Nifti1Image) -> float:
    img = nib.load(str(image_path))
    if img.shape[:3] != mask_img.shape[:3] or not np.allclose(img.affine, mask_img.affine, atol=1e-3):
        try:
            from nilearn.image import resample_to_img

            img = resample_to_img(img, mask_img, interpolation="continuous", force_resample=True, copy_header=True)
        except Exception as exc:
            raise RuntimeError(f"Image grid differs and resampling failed for {image_path}: {exc}") from exc
    data = np.asarray(img.get_fdata(), dtype=np.float32)
    mask = np.asarray(mask_img.get_fdata(), dtype=bool)
    vals = data[mask]
    vals = vals[np.isfinite(vals)]
    return float(vals.mean()) if vals.size else np.nan


def extract_run_values(l2_dir: Path, masks: dict[str, nib.Nifti1Image], out_dir: Path) -> pd.DataFrame:
    manifest_path = l2_dir / "read_modulation_by_run_manifest" / "contrast_manifest.csv"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing run contrast manifest: {manifest_path}")
    manifest = pd.read_csv(manifest_path)
    rows = []
    missing = []
    for _, row in manifest.iterrows():
        subject_id = row["subject_id"]
        for run in range(1, 6):
            col = f"run_{run:02d}_path"
            raw_path = str(row[col]) if col in row.index and pd.notna(row[col]) else ""
            path = Path(raw_path) if raw_path and raw_path.lower() != "nan" else l2_dir.parent / "GLM" / subject_id / "read" / f"con_{run:04d}.nii"
            if not path.exists():
                missing.append({"subject_id": subject_id, "run": run, "path": str(path)})
                continue
            for roi_name, mask_img in masks.items():
                rows.append(
                    {
                        "roi_name": roi_name,
                        "subject_id": subject_id,
                        "subject_num": subject_number(subject_id),
                        "run": run,
                        "contrast_path": str(path),
                        "beta": extract_image_mean(path, mask_img),
                    }
                )
    missing_df = pd.DataFrame(missing)
    missing_df.to_csv(out_dir / "missing_first_level_contrast_paths.csv", index=False, encoding="utf-8-sig")
    values = pd.DataFrame(rows)
    if not values.empty:
        values.to_csv(out_dir / "top_cluster_run_beta_long.csv", index=False, encoding="utf-8-sig")
    return values


def load_behavior(path: Path, requested_columns: list[str] | None) -> tuple[pd.DataFrame, list[str]]:
    behavior = pd.read_csv(path)
    if "subj" not in behavior.columns:
        raise RuntimeError(f"Behavior file must contain a subj column: {path}")
    behavior["subject_num"] = pd.to_numeric(behavior["subj"], errors="coerce")
    if requested_columns is None:
        candidates = [
            col
            for col in behavior.columns
            if col not in EXCLUDE_BEHAVIOR_COLUMNS and pd.to_numeric(behavior[col], errors="coerce").notna().sum() >= 3
        ]
    else:
        candidates = requested_columns
    columns = [col for col in candidates if col in behavior.columns and col not in EXCLUDE_BEHAVIOR_COLUMNS]
    if not columns:
        raise RuntimeError(f"None of the requested behavior columns exist in {path}")
    for col in columns:
        behavior[col] = pd.to_numeric(behavior[col], errors="coerce")
    return behavior[["subject_num", "subj", *columns]].copy(), columns


def correlate(values: pd.DataFrame, behavior: pd.DataFrame, behavior_columns: list[str], out_dir: Path) -> pd.DataFrame:
    subject_mean = (
        values.groupby(["roi_name", "subject_id", "subject_num"], as_index=False)
        .agg(beta_mean=("beta", "mean"), beta_sd=("beta", "std"), n_runs=("beta", "count"))
    )
    merged = subject_mean.merge(behavior, on="subject_num", how="left")
    merged.to_csv(out_dir / "top_cluster_subject_mean_beta_behavior.csv", index=False, encoding="utf-8-sig")

    rows = []
    excluded_rows = []
    for roi_name, sub in merged.groupby("roi_name"):
        for col in behavior_columns:
            pair = sub[["subject_id", "subject_num", "beta_mean", col]].dropna().copy()
            pair["beta_mean"] = pd.to_numeric(pair["beta_mean"], errors="coerce")
            pair[col] = pd.to_numeric(pair[col], errors="coerce")
            pair = pair.dropna(subset=["beta_mean", col])
            raw_pr, raw_pp, raw_sr, raw_sp = np.nan, np.nan, np.nan, np.nan
            if len(pair) >= 3 and pair[col].nunique() >= 2:
                raw_pr, raw_pp = stats.pearsonr(pair["beta_mean"], pair[col])
                raw_sr, raw_sp = stats.spearmanr(pair["beta_mean"], pair[col])
            keep = iqr_keep_mask(pair, ["beta_mean", col])
            excluded = pair.loc[~keep].copy()
            for _, excluded_row in excluded.iterrows():
                excluded_rows.append(
                    {
                        "roi_name": roi_name,
                        "behavior": col,
                        "subject_id": excluded_row["subject_id"],
                        "subject_num": excluded_row["subject_num"],
                        "beta_mean": excluded_row["beta_mean"],
                        "behavior_value": excluded_row[col],
                        "iqr_multiplier": IQR_OUTLIER_MULTIPLIER,
                    }
                )
            filtered = pair.loc[keep].copy()
            if len(filtered) < 3 or filtered[col].nunique() < 2:
                rows.append(
                    {
                        "roi_name": roi_name,
                        "behavior": col,
                        "outlier_rule": f"IQR_{IQR_OUTLIER_MULTIPLIER:g}",
                        "n_raw": len(pair),
                        "n": len(filtered),
                        "n_iqr_excluded": len(excluded),
                        "excluded_subjects": ";".join(excluded["subject_id"].astype(str).tolist()),
                        "pearson_r_raw": raw_pr,
                        "pearson_p_raw": raw_pp,
                        "spearman_r_raw": raw_sr,
                        "spearman_p_raw": raw_sp,
                        "pearson_r": np.nan,
                        "pearson_p": np.nan,
                        "spearman_r": np.nan,
                        "spearman_p": np.nan,
                    }
                )
                continue
            pr, pp = stats.pearsonr(filtered["beta_mean"], filtered[col])
            sr, sp = stats.spearmanr(filtered["beta_mean"], filtered[col])
            rows.append(
                {
                    "roi_name": roi_name,
                    "behavior": col,
                    "outlier_rule": f"IQR_{IQR_OUTLIER_MULTIPLIER:g}",
                    "n_raw": len(pair),
                    "n": len(filtered),
                    "n_iqr_excluded": len(excluded),
                    "excluded_subjects": ";".join(excluded["subject_id"].astype(str).tolist()),
                    "pearson_r_raw": raw_pr,
                    "pearson_p_raw": raw_pp,
                    "spearman_r_raw": raw_sr,
                    "spearman_p_raw": raw_sp,
                    "pearson_r": pr,
                    "pearson_p": pp,
                    "spearman_r": sr,
                    "spearman_p": sp,
                }
            )
    corr = pd.DataFrame(rows)
    corr.to_csv(out_dir / "top_cluster_beta_behavior_correlations.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(excluded_rows).to_csv(
        out_dir / "top_cluster_beta_behavior_iqr_excluded_points.csv",
        index=False,
        encoding="utf-8-sig",
    )
    return corr


def plot_run_distribution(values: pd.DataFrame, out_dir: Path) -> None:
    roi_names = list(values["roi_name"].dropna().unique())
    if not roi_names:
        return
    fig, axes = plt.subplots(1, len(roi_names), figsize=(5.2 * len(roi_names), 4.5), squeeze=False)
    for ax, roi_name in zip(axes[0], roi_names):
        sub_values = values.loc[values["roi_name"].eq(roi_name)].copy()
        run_values = [sub_values.loc[sub_values["run"] == run, "beta"].dropna().to_numpy() for run in range(1, 6)]
        rng = np.random.default_rng(stable_seed(roi_name))
        for run, vals in enumerate(run_values, start=1):
            if len(vals) == 0:
                continue
            jitter = rng.uniform(-0.16, 0.16, size=len(vals))
            ax.scatter(
                np.full(len(vals), run, dtype=float) + jitter,
                vals,
                s=22,
                color=FIG_COLORS["point"],
                alpha=0.58,
                edgecolor="white",
                linewidth=0.3,
                zorder=1,
            )
        box = ax.boxplot(run_values, labels=PASSAGE_LABELS, showfliers=False, patch_artist=True, zorder=2)
        for patch in box["boxes"]:
            patch.set_facecolor("#F2F2F2")
            patch.set_alpha(0.78)
        means = [np.nanmean(v) if len(v) else np.nan for v in run_values]
        ax.scatter(range(1, 6), means, color="#d62728", marker="D", s=34, zorder=3)
        ax.axhline(0, color="0.25", linewidth=0.8)
        ax.set_title(ROI_DISPLAY_NAMES.get(roi_name, roi_name))
        ax.set_xlabel("Reading passage")
        ax.set_ylabel("Contrast estimate (β)")
        ax.tick_params(axis="x", labelrotation=30)
        for label in ax.get_xticklabels():
            label.set_ha("right")
    fig.tight_layout()
    fig.savefig(platform_path(out_dir / "top_cluster_run_beta_distribution.png"), dpi=220)
    plt.close(fig)

    apply_publication_style()
    ordered = [roi for roi in ROI_DISPLAY_NAMES if roi in roi_names]
    ordered.extend([roi for roi in roi_names if roi not in ordered])
    fig, axes = plt.subplots(1, len(ordered), figsize=(7.2, 2.25), squeeze=False, sharex=True)
    for i, (ax, roi_name) in enumerate(zip(axes[0], ordered)):
        sub_values = values.loc[values["roi_name"].eq(roi_name)].copy()
        run_values = [sub_values.loc[sub_values["run"] == run, "beta"].dropna().to_numpy() for run in range(1, 6)]
        rng = np.random.default_rng(stable_seed(roi_name))
        for run, vals in enumerate(run_values, start=1):
            if len(vals) == 0:
                continue
            jitter = rng.uniform(-0.14, 0.14, size=len(vals))
            ax.scatter(
                np.full(len(vals), run, dtype=float) + jitter,
                vals,
                s=10,
                color=FIG_COLORS["point"],
                alpha=0.5,
                edgecolor="white",
                linewidth=0.2,
                zorder=1,
            )
        box = ax.boxplot(
            run_values,
            positions=np.arange(1, 6),
            widths=0.55,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "#222222", "linewidth": 1.0},
            whiskerprops={"color": "#444444", "linewidth": 0.8},
            capprops={"color": "#444444", "linewidth": 0.8},
            boxprops={"edgecolor": "#444444", "linewidth": 0.8},
        )
        for patch in box["boxes"]:
            patch.set_facecolor("#F2F2F2")
            patch.set_alpha(0.78)
        means = [np.nanmean(v) if len(v) else np.nan for v in run_values]
        ax.scatter(
            list(range(1, 6)),
            means,
            color=FIG_COLORS["mean"],
            marker="D",
            s=14,
            zorder=3,
            label="Run mean",
        )
        ax.axhline(0, color="#666666", linewidth=0.7, linestyle="--", zorder=0)
        ax.set_title(ROI_DISPLAY_NAMES.get(roi_name, roi_name), pad=5)
        ax.set_xticks(range(1, 6))
        ax.set_xticklabels(PASSAGE_LABELS, rotation=45, ha="right")
        ax.set_xlabel("Reading passage")
        if i == 0:
            ax.set_ylabel("Contrast estimate (β)")
        else:
            ax.set_ylabel("")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(length=3)
        n_subjects = sub_values["subject_id"].nunique()
        ax.text(0.02, 0.97, f"n={n_subjects}", transform=ax.transAxes, ha="left", va="top", fontsize=7)
    fig.subplots_adjust(wspace=0.32, bottom=0.34, left=0.09, right=0.995, top=0.86)
    save_publication_figure(fig, out_dir / "publication_top_cluster_run_beta_distribution")
    plt.close(fig)


def fit_mixedlm_with_fallback(formula: str, data: pd.DataFrame):
    last_error = ""
    for method in ["lbfgs", "powell", "cg", "bfgs", "nm"]:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result = smf.mixedlm(formula, data, groups=data["subject_id"]).fit(
                    reml=False,
                    method=method,
                    disp=False,
                    maxiter=2000,
                )
            return result, method, ""
        except Exception as exc:
            last_error = repr(exc)
    return None, "", last_error


def run_beta_run_effect_lmm(values: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    rows = []
    for roi_name, sub in values.groupby("roi_name"):
        model_data = sub[["subject_id", "run", "beta"]].dropna().copy()
        model_data["run_cat"] = model_data["run"].astype(int).astype("category")
        run_counts = model_data.groupby("run_cat", observed=False)["beta"].size()
        full, full_method, full_error = fit_mixedlm_with_fallback("beta ~ C(run_cat)", model_data)
        null, null_method, null_error = fit_mixedlm_with_fallback("beta ~ 1", model_data)
        if full is not None and null is not None:
            lr_stat = max(0.0, float(2 * (full.llf - null.llf)))
            df_effect = int(model_data["run_cat"].nunique() - 1)
            p_value = float(stats.chi2.sf(lr_stat, df_effect))
            full_llf = float(full.llf)
            null_llf = float(null.llf)
            converged = bool(full.converged and null.converged)
            error = ""
        else:
            lr_stat = np.nan
            df_effect = int(model_data["run_cat"].nunique() - 1)
            p_value = np.nan
            full_llf = np.nan
            null_llf = np.nan
            converged = False
            error = f"full={full_error}; null={null_error}"
        rows.append(
            {
                "roi_name": roi_name,
                "roi_label": ROI_DISPLAY_NAMES.get(roi_name, roi_name),
                "model": "beta ~ C(run) + (1 | subject_id)",
                "test": "likelihood_ratio_full_vs_intercept_only",
                "n_total": int(len(model_data)),
                "n_subjects": int(model_data["subject_id"].nunique()),
                "run1_n": int(run_counts.get(1, 0)),
                "run2_n": int(run_counts.get(2, 0)),
                "run3_n": int(run_counts.get(3, 0)),
                "run4_n": int(run_counts.get(4, 0)),
                "run5_n": int(run_counts.get(5, 0)),
                "lr_chi2": lr_stat,
                "df": df_effect,
                "p_value": p_value,
                "full_llf": full_llf,
                "null_llf": null_llf,
                "full_optimizer": full_method,
                "null_optimizer": null_method,
                "converged": converged,
                "error": error,
            }
        )
    lmm = pd.DataFrame(rows)
    lmm.to_csv(out_dir / "top_cluster_run_beta_lmm_run_effect.csv", index=False, encoding="utf-8-sig")
    return lmm


def plot_selected_cognitive_scatters(subject_behavior: pd.DataFrame, corr: pd.DataFrame, out_dir: Path) -> None:
    # Remove the deprecated heatmap outputs when rerunning this script.
    for suffix in [".png", ".pdf"]:
        old_heatmap = out_dir / f"publication_top_cluster_beta_8behav_pearson_heatmap{suffix}"
        if old_heatmap.exists():
            old_heatmap.unlink()

    labels = dict(PRESELECTED_COGNITIVE_COLUMNS)
    selected = corr.loc[corr["behavior"].isin(labels)].copy()
    if selected.empty:
        return

    for _, row in selected.iterrows():
        roi_name = row["roi_name"]
        col = row["behavior"]
        label = labels.get(col, col)
        sub = subject_behavior.loc[subject_behavior["roi_name"].eq(roi_name)]
        pair = sub[["subject_id", "beta_mean", col]].dropna()
        if len(pair) < 3:
            continue
        pair["beta_mean"] = pd.to_numeric(pair["beta_mean"], errors="coerce")
        pair[col] = pd.to_numeric(pair[col], errors="coerce")
        pair = pair.dropna(subset=["beta_mean", col])
        keep = iqr_keep_mask(pair, ["beta_mean", col])
        pair = pair.loc[keep].copy()
        if len(pair) < 3:
            continue
        slope, intercept, r, p, _ = stats.linregress(pair[col], pair["beta_mean"])
        xs = np.linspace(pair[col].min(), pair[col].max(), 100)

        apply_publication_style()
        fig, ax = plt.subplots(figsize=(2.45, 2.2))
        ax.scatter(
            pair[col],
            pair["beta_mean"],
            s=18,
            color=FIG_COLORS["point"],
            alpha=0.78,
            edgecolor="white",
            linewidth=0.35,
        )
        ax.plot(xs, intercept + slope * xs, color=FIG_COLORS["fit"], linewidth=1.1)
        ax.set_xlabel(label)
        ax.set_ylabel("Mean contrast estimate")
        ax.set_title(ROI_DISPLAY_NAMES.get(roi_name, roi_name), pad=5)
        ax.text(
            0.03,
            0.97,
            f"r={r:.2f}, p={p:.3f}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=7,
        )
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
        save_publication_figure(fig, out_dir / f"publication_scatter_{safe_name(roi_name)}_beta_vs_{safe_name(label)}")
        plt.close(fig)


def write_summary(
    out_dir: Path,
    counts: pd.DataFrame,
    status: pd.DataFrame,
    site_stats: pd.DataFrame,
    site_sentence: str,
    top_clusters: pd.DataFrame,
    values: pd.DataFrame,
    corr: pd.DataFrame | None,
    run_effect: pd.DataFrame | None,
) -> None:
    lines = [
        "Supplement analyses for label_l2pro_relax",
        "",
        "Collection-site coding:",
        f"  {site_sentence}",
        "",
        "Label distribution by site:",
        status.to_string(index=False),
        "",
        "Valid-label counts by site:",
        counts.to_string(index=False),
        "",
        "Site distribution tests:",
        site_stats.to_string(index=False),
        "",
        "Top cluster-FWE significant clusters:",
        top_clusters[
            ["roi_name", "cluster_index", "brain_region", "mni_coord", "t_value", "p_cluster_FWEcorr", "cluster_k", "all_peak_regions"]
        ].to_string(index=False),
        "",
    ]
    if values.empty:
        lines.extend(
            [
                "Run-wise beta extraction:",
                "  No beta values were extracted because first-level contrast paths were not readable here.",
                "  See missing_first_level_contrast_paths.csv and rerun this script on the server where /data1 paths exist.",
            ]
        )
    else:
        lines.extend(
            [
                "Run-wise beta extraction:",
                f"  n_subjects={values['subject_id'].nunique()}",
                f"  n_subject_run_roi_rows={len(values)}",
                "",
                "Run-wise LMM run-effect test across five runs:",
                "  model: beta ~ C(run) + (1 | subject_id)",
            ]
        )
        if run_effect is not None and not run_effect.empty:
            for _, row in run_effect.iterrows():
                lines.append(
                    f"  {row['roi_name']}: LR chi2({int(row['df'])})={row['lr_chi2']:.4g}, p={row['p_value']:.4g}"
                )
        lines.extend(
            [
                "",
                f"Selected Pearson correlations after IQR filtering ({IQR_OUTLIER_MULTIPLIER:g} x IQR on beta and behavior):",
            ]
        )
        assert corr is not None
        labels = dict(PRESELECTED_COGNITIVE_COLUMNS)
        selected = corr.loc[corr["behavior"].isin(labels)].sort_values(["roi_name", "behavior"])
        for _, row in selected.iterrows():
            n_raw = int(row["n_raw"]) if "n_raw" in row and pd.notna(row["n_raw"]) else int(row["n"])
            n_excluded = int(row["n_iqr_excluded"]) if "n_iqr_excluded" in row and pd.notna(row["n_iqr_excluded"]) else 0
            lines.append(
                f"  {row['roi_name']} / {row['behavior']}: n={int(row['n'])}/{n_raw}, "
                f"excluded={n_excluded}, r={row['pearson_r']:.4g}, p={row['pearson_p']:.4g}"
            )
    (out_dir / "README.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    counts, status, site_stats, site_sentence = summarize_label_by_site(args.labels_csv.resolve(), out_dir)
    peak_table = load_peak_table(args.l2_dir.resolve())
    top_clusters = select_top_clusters(peak_table, args.top_n, out_dir)
    masks = build_cluster_masks(args.l2_dir.resolve(), peak_table, top_clusters, out_dir)
    values = extract_run_values(args.l2_dir.resolve(), masks, out_dir)

    corr = None
    run_effect = None
    if not values.empty:
        default_behavior_columns = [col for col, _ in PRESELECTED_COGNITIVE_COLUMNS]
        requested_columns = args.behavior_columns if args.behavior_columns is not None else default_behavior_columns
        behavior, behavior_columns = load_behavior(args.behavior_csv.resolve(), requested_columns)
        corr = correlate(values, behavior, behavior_columns, out_dir)
        subject_behavior = pd.read_csv(out_dir / "top_cluster_subject_mean_beta_behavior.csv")
        plot_run_distribution(values, out_dir)
        run_effect = run_beta_run_effect_lmm(values, out_dir)
        plot_selected_cognitive_scatters(subject_behavior, corr, out_dir)

    write_summary(out_dir, counts, status, site_stats, site_sentence, top_clusters, values, corr, run_effect)
    print(f"Done. Wrote outputs to {out_dir}")
    if values.empty:
        print("No first-level contrast images were readable here; rerun on the server to complete beta extraction.")


if __name__ == "__main__":
    main()
