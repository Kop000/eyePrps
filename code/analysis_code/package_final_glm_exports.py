#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Package final PRP-score GLM exports into the legacy derived_exports layout."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_L2_DIR = (
    PROJECT_ROOT
    / "correct_analysis"
    / "analysis"
    / "results"
    / "label_l2pro_relax"
    / "glm_l2scores_final_main"
)


def direction_from_contrast(value: str) -> str:
    text = str(value).lower()
    if "negative" in text:
        return "Negative"
    if "positive" in text:
        return "Positive"
    return ""


def make_mni(row: pd.Series) -> str:
    return f"[{row['MNI x']:.1f} {row['MNI y']:.1f} {row['MNI z']:.1f}]"


def make_paper_tables(l2_dir: Path) -> list[Path]:
    derived = l2_dir / "derived_exports"
    source = derived / "across_texts_single" / "SPM_cluster_results.csv"
    out_dir = derived / "across_texts_tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    if not source.exists():
        raise FileNotFoundError(source)

    table = pd.read_csv(source)
    if table.empty:
        paper = pd.DataFrame(
            columns=[
                "Direction",
                "Primary region",
                "Peak MNI coordinate",
                "Peak t",
                "Cluster size (k)",
                "Threshold",
            ]
        )
    else:
        paper = table.copy()
        paper["Direction"] = paper["Contrast"].map(direction_from_contrast)
        paper["Peak MNI coordinate"] = paper.apply(make_mni, axis=1)
        paper["Peak t"] = pd.to_numeric(paper["Peak t"], errors="coerce").round(2)
        paper = paper.rename(columns={"Brain region": "Primary region", "k": "Cluster size (k)"})
        paper["Threshold"] = "voxel p < .001 uncorrected, k >= 10"
        paper = paper[
            [
                "Direction",
                "Primary region",
                "Hemisphere",
                "Peak MNI coordinate",
                "Peak t",
                "Cluster size (k)",
                "Threshold",
            ]
        ].sort_values(["Direction", "Peak t"], ascending=[True, False])

    paths = [
        out_dir / "spm_p001_k10_python_cluster_table_paper_ready.csv",
        out_dir / "spm_p001_k10_python_cluster_table_simple.csv",
    ]
    for path in paths:
        paper.to_csv(path, index=False, encoding="utf-8-sig")

    readme = out_dir / "README.txt"
    readme.write_text(
        "\n".join(
            [
                "Final PRP-score GLM table exports.",
                "",
                "These tables were generated from Python-thresholded SPM t maps.",
                "Threshold: voxel-wise p < .001 uncorrected, one-sided; cluster size k >= 10 voxels.",
                "Cluster-level FWE values are not reported here because no SPM GUI cluster-FWE export table was available in this result directory.",
                "For manuscript-level cluster-FWE reporting, export/check the corresponding SPM Results table separately.",
            ]
        ),
        encoding="utf-8",
    )
    paths.append(readme)
    return paths


def make_legacy_named_single_dir(l2_dir: Path) -> Path:
    derived = l2_dir / "derived_exports"
    src = derived / "across_texts_single"
    dst = src / "voxel_p001_k10"
    dst.mkdir(parents=True, exist_ok=True)

    for name in [
        "SPM_cluster_results.csv",
        "SPM_cluster_results.xlsx",
        "SPM_cluster_results_README.txt",
        "spmT_0001_voxel_0p001_unc_thresholded.nii.gz",
        "spmT_0002_voxel_0p001_unc_thresholded.nii.gz",
    ]:
        source = src / name
        if source.exists():
            shutil.copy2(source, dst / name)

    for subdir in ["figures", "plot_data"]:
        source_dir = src / subdir
        if source_dir.exists():
            target_name = "figs" if subdir == "figures" else subdir
            target_dir = dst / target_name
            target_dir.mkdir(parents=True, exist_ok=True)
            for source_file in source_dir.glob("*"):
                if source_file.is_file():
                    shutil.copy2(source_file, target_dir / source_file.name)

    note = dst / "README.txt"
    note.write_text(
        "\n".join(
            [
                "Legacy-style folder for the final PRP-score GLM across-texts export.",
                "",
                "Name uses voxel_p001_k10 rather than clusterFWE005 because these outputs are based on Python thresholding:",
                "- voxel-wise p < .001 uncorrected, one-sided",
                "- cluster size k >= 10 voxels",
                "",
                "No SPM GUI cluster-FWE table was present, so pFWE-cluster is not used for filtering here.",
            ]
        ),
        encoding="utf-8",
    )
    return dst


def write_summary(l2_dir: Path, paths: list[Path], legacy_dir: Path) -> Path:
    summary = l2_dir / "derived_exports" / "README.md"
    lines = [
        "# Final PRP-Score GLM Derived Exports",
        "",
        "Generated from:",
        f"`{l2_dir.as_posix()}`",
        "",
        "Main outputs:",
        f"- Across-texts single export: `{(l2_dir / 'derived_exports' / 'across_texts_single').as_posix()}`",
        f"- Legacy-style threshold folder: `{legacy_dir.as_posix()}`",
        f"- Across-texts paper tables: `{(l2_dir / 'derived_exports' / 'across_texts_tables').as_posix()}`",
        f"- Conjunction tables: `{(l2_dir / 'derived_exports' / 'conjunction_tables').as_posix()}`",
        f"- Conjunction visualizations: `{(l2_dir / 'derived_exports' / 'conjunction_visualizations').as_posix()}`",
        "",
        "Threshold note:",
        "- Across-texts cluster tables are Python-thresholded at voxel-wise p < .001 uncorrected, one-sided, k >= 10 voxels.",
        "- Cluster-level FWE values are not available unless an SPM GUI/Results-table export is added.",
        "- The p0p001_min5 conjunction mask in this local result is empty, so conjunction detail tables contain 0 rows.",
        "",
        "Generated files:",
    ]
    lines.extend(f"- `{path.as_posix()}`" for path in paths)
    summary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--l2-dir", type=Path, default=DEFAULT_L2_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    l2_dir = args.l2_dir
    paths = make_paper_tables(l2_dir)
    legacy_dir = make_legacy_named_single_dir(l2_dir)
    summary = write_summary(l2_dir, paths, legacy_dir)
    print(f"Paper tables: {l2_dir / 'derived_exports' / 'across_texts_tables'}")
    print(f"Legacy-style folder: {legacy_dir}")
    print(f"Summary: {summary}")


if __name__ == "__main__":
    main()
