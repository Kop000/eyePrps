#!/usr/bin/env python
"""Create report-style brain figures and AAL labels for an SPM result export.

Inputs are the report folders produced by export_spm_cross_run_results.m, e.g.
report_p0p001_clusterp0p05_con0001 containing:
  - cross_run_thresholded_p001_clusterFWE05.nii
  - paper_cluster_table_p001_clusterFWE05.csv

The script writes Nilearn PNG figures and an AAL/AAL3-labeled cluster table.
If --atlas-img/--atlas-labels are not provided, it fetches Nilearn's AAL 3v2.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".matplotlib_cache"))
os.environ.setdefault("NILEARN_DATA", str(PROJECT_ROOT / ".nilearn_data"))

import nibabel as nib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from nilearn import datasets, image, plotting, surface


DEFAULT_REPORT = (
    PROJECT_ROOT
    / "correct_analysis"
    / "analysis"
    / "results"
    / "label_l2pro_relax"
    / "glm"
    / "L2"
    / "read_modulation_across_texts_subject_contrast"
    / "report_p0p001_clusterp0p05_con0001"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--thresholded-nii", type=Path, default=None)
    parser.add_argument("--cluster-table", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--atlas-img", type=Path, default=None, help="Optional AAL3/AAL label NIfTI.")
    parser.add_argument(
        "--atlas-labels",
        type=Path,
        default=None,
        help="Optional labels CSV/TSV with index/id and label/name columns.",
    )
    parser.add_argument("--threshold", type=float, default=1e-6, help="Display threshold for nonzero map.")
    parser.add_argument("--skip-atlas", action="store_true", help="Only make figures; skip atlas labeling.")
    parser.add_argument("--top-clusters", type=int, default=20, help="Also plot only the largest N clusters.")
    parser.add_argument(
        "--display-smoothing-fwhm",
        type=float,
        default=4.0,
        help="FWHM in mm for visualization-only smoothed top-cluster map.",
    )
    parser.add_argument("--max-slices", type=int, default=12)
    parser.add_argument("--title", default="Across-texts subject contrast, p<.001 unc, cluster pFWE<.05")
    return parser.parse_args()


def load_label_table(atlas_img: Path | None, atlas_labels: Path | None):
    if atlas_img is None:
        atlas = datasets.fetch_atlas_aal(version="3v2")
        labels = pd.DataFrame(
            {
                "index": [int(x) for x in atlas.indices],
                "label": list(atlas.labels),
            }
        )
        return Path(atlas.maps), labels, "AAL 3v2"

    if atlas_labels is None:
        raise ValueError("--atlas-labels is required when --atlas-img is provided")

    sep = "\t" if atlas_labels.suffix.lower() in {".tsv", ".txt"} else ","
    labels = pd.read_csv(atlas_labels, sep=sep)
    lower_cols = {c.lower(): c for c in labels.columns}
    id_col = lower_cols.get("index") or lower_cols.get("id") or lower_cols.get("value")
    label_col = lower_cols.get("label") or lower_cols.get("name") or lower_cols.get("region")
    if id_col is None or label_col is None:
        raise ValueError("Atlas labels need index/id/value and label/name/region columns")
    labels = labels[[id_col, label_col]].rename(columns={id_col: "index", label_col: "label"})
    labels["index"] = labels["index"].astype(int)
    return atlas_img, labels, atlas_img.stem


def atlas_label_for_mni(atlas_nii, label_lookup: dict[int, str], xyz):
    voxel = nib.affines.apply_affine(np.linalg.inv(atlas_nii.affine), np.asarray(xyz, dtype=float))
    ijk = np.round(voxel).astype(int)
    if np.any(ijk < 0) or np.any(ijk >= atlas_nii.shape[:3]):
        return "Outside atlas"
    value = int(round(float(atlas_nii.get_fdata()[tuple(ijk)])))
    return label_lookup.get(value, "Unknown")


def choose_display_coords(cluster_table: pd.DataFrame, max_slices: int) -> list[tuple[float, float, float]]:
    if cluster_table.empty:
        return []
    top = cluster_table.sort_values("peak_t", ascending=False).head(max_slices)
    return list(zip(top["peak_mni_x"], top["peak_mni_y"], top["peak_mni_z"]))


def stat_limits(stat_img):
    data = np.asarray(stat_img.get_fdata(), dtype=float)
    vals = data[np.isfinite(data) & (data != 0)]
    if vals.size == 0:
        return 0.0, 1.0
    return 0.0, float(np.nanmax(vals))


def combine_png_grid(image_paths, labels, out_path: Path, title: str):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), facecolor="white")
    for ax, path, label in zip(axes.ravel(), image_paths, labels):
        ax.imshow(plt.imread(path))
        ax.set_title(label, fontsize=12, fontweight="bold")
        ax.axis("off")
    fig.suptitle(title, fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_surface_figures(stat_img, out_dir: Path, title: str, threshold: float):
    out_dir.mkdir(parents=True, exist_ok=True)
    fsaverage = datasets.fetch_surf_fsaverage(mesh="fsaverage5", data_dir=str(PROJECT_ROOT / ".nilearn_data"))
    _, vmax = stat_limits(stat_img)
    views = [
        ("left", "lateral", fsaverage.infl_left, fsaverage.sulc_left, "paper_surface_left_lateral.png"),
        ("left", "medial", fsaverage.infl_left, fsaverage.sulc_left, "paper_surface_left_medial.png"),
        ("right", "lateral", fsaverage.infl_right, fsaverage.sulc_right, "paper_surface_right_lateral.png"),
        ("right", "medial", fsaverage.infl_right, fsaverage.sulc_right, "paper_surface_right_medial.png"),
    ]
    textures = {
        "left": surface.vol_to_surf(stat_img, fsaverage.pial_left, inner_mesh=fsaverage.white_left),
        "right": surface.vol_to_surf(stat_img, fsaverage.pial_right, inner_mesh=fsaverage.white_right),
    }
    out_paths = []
    labels = []
    for hemi, view, mesh, sulc, filename in views:
        out_png = out_dir / filename
        plotting.plot_surf_stat_map(
            surf_mesh=mesh,
            stat_map=textures[hemi],
            bg_map=sulc,
            hemi=hemi,
            view=view,
            threshold=threshold,
            cmap="autumn",
            colorbar=True,
            vmin=0,
            vmax=vmax,
            bg_on_data=False,
            title=f"{hemi.capitalize()} {view}",
            output_file=str(out_png),
        )
        out_paths.append(out_png)
        labels.append(f"{hemi.capitalize()} {view}")

    combine_png_grid(
        out_paths,
        labels,
        out_dir / "paper_surface_lateral_medial_2x2.png",
        f"{title}\nSurface projection, color = T value",
    )


def make_top_cluster_img(thresholded_nii: Path, report_dir: Path, out_dir: Path, top_n: int):
    voxel_table_path = report_dir / "cross_run_all_voxels_p001_clusterFWE05.csv"
    if top_n <= 0 or not voxel_table_path.exists():
        return None, None

    voxel_table = pd.read_csv(voxel_table_path)
    if voxel_table.empty:
        return None, None

    top_clusters = (
        voxel_table[["cluster_id", "cluster_k_voxels"]]
        .drop_duplicates()
        .sort_values(["cluster_k_voxels", "cluster_id"], ascending=[False, True])
        .head(top_n)["cluster_id"]
        .tolist()
    )
    img = nib.load(str(thresholded_nii))
    data = np.zeros(img.shape, dtype=np.float32)
    keep = voxel_table[voxel_table["cluster_id"].isin(top_clusters)]
    source_data = img.get_fdata()
    for row in keep.itertuples(index=False):
        i = int(row.voxel_i) - 1
        j = int(row.voxel_j) - 1
        k = int(row.voxel_k) - 1
        if 0 <= i < data.shape[0] and 0 <= j < data.shape[1] and 0 <= k < data.shape[2]:
            data[i, j, k] = source_data[i, j, k]

    top_img = nib.Nifti1Image(data, img.affine, img.header)
    top_path = out_dir / f"paper_top{top_n}_clusters_thresholded.nii.gz"
    nib.save(top_img, str(top_path))
    return top_path, top_clusters


def make_top_cluster_figures(thresholded_nii: Path, report_dir: Path, cluster_table: pd.DataFrame, out_dir: Path, title: str, threshold: float, top_n: int, smoothing_fwhm: float):
    top_path, top_clusters = make_top_cluster_img(thresholded_nii, report_dir, out_dir, top_n)
    if top_path is None:
        return

    top_table = cluster_table.head(0).copy()
    if "cluster_id" in cluster_table.columns:
        top_table = cluster_table[cluster_table["cluster_id"].isin(top_clusters)].copy()
    elif "k" in cluster_table.columns:
        top_table = cluster_table.sort_values("k", ascending=False).head(top_n).copy()
    if top_table.empty:
        top_table = cluster_table.sort_values("k", ascending=False).head(top_n).copy()

    top_img = image.load_img(str(top_path))
    make_surface_figures(
        top_img,
        out_dir / f"top{top_n}_surf",
        f"{title}\nLargest {top_n} clusters only",
        threshold,
    )

    bg_img = datasets.load_mni152_template(resolution=2)
    coords = choose_display_coords(top_table, 8)
    if coords:
        z_coords = sorted({round(c[2], 1) for c in coords[:8]})
        plotting.plot_stat_map(
            top_img,
            bg_img=bg_img,
            display_mode="z",
            cut_coords=z_coords,
            threshold=threshold,
            colorbar=True,
            cmap="autumn",
            annotate=True,
            draw_cross=False,
            title=f"Largest {top_n} clusters, axial slices",
            output_file=str(out_dir / f"paper_top{top_n}_clusters_axial_z.png"),
        )

    if smoothing_fwhm and smoothing_fwhm > 0:
        smooth_img = image.smooth_img(top_img, smoothing_fwhm)
        smooth_path = out_dir / f"paper_top{top_n}_clusters_smoothed{str(smoothing_fwhm).replace('.', 'p')}mm_display_only.nii.gz"
        smooth_img.to_filename(str(smooth_path))
        make_surface_figures(
            smooth_img,
            out_dir / f"top{top_n}_surf_smooth",
            f"{title}\nLargest {top_n} clusters, smoothed for display only",
            threshold,
        )


def make_figures(thresholded_nii: Path, report_dir: Path, cluster_table: pd.DataFrame, out_dir: Path, title: str, threshold: float, top_clusters: int, display_smoothing_fwhm: float):
    out_dir.mkdir(parents=True, exist_ok=True)
    stat_img = image.load_img(str(thresholded_nii))
    bg_img = datasets.load_mni152_template(resolution=2)
    coords = choose_display_coords(cluster_table, 8)
    _, vmax = stat_limits(stat_img)

    plotting.plot_glass_brain(
        stat_img,
        display_mode="lyrz",
        threshold=threshold,
        colorbar=True,
        cmap="autumn",
        vmax=vmax,
        plot_abs=False,
        title=f"{title}\nGlass brain, color = T value",
        output_file=str(out_dir / "nilearn_glass_brain_lryz.png"),
    )

    plotting.plot_stat_map(
        stat_img,
        bg_img=bg_img,
        display_mode="ortho",
        threshold=threshold,
        colorbar=True,
        cmap="autumn",
        vmax=vmax,
        cut_coords=None,
        title=f"{title}\nOrtho view, color = T value",
        output_file=str(out_dir / "nilearn_ortho_stat_map.png"),
    )

    if coords:
        x_coords = sorted({round(c[0], 1) for c in coords[:6]})
        y_coords = sorted({round(c[1], 1) for c in coords[:6]})
        z_coords = sorted({round(c[2], 1) for c in coords[:8]})
        plotting.plot_stat_map(
            stat_img,
            bg_img=bg_img,
            display_mode="x",
            cut_coords=x_coords,
            threshold=threshold,
            colorbar=True,
            cmap="autumn",
            vmax=vmax,
            annotate=True,
            draw_cross=False,
            title="Sagittal slices through top peaks",
            output_file=str(out_dir / "nilearn_peak_sagittal_x.png"),
        )
        plotting.plot_stat_map(
            stat_img,
            bg_img=bg_img,
            display_mode="y",
            cut_coords=y_coords,
            threshold=threshold,
            colorbar=True,
            cmap="autumn",
            vmax=vmax,
            annotate=True,
            draw_cross=False,
            title="Coronal slices through top peaks",
            output_file=str(out_dir / "nilearn_peak_coronal_y.png"),
        )
        plotting.plot_stat_map(
            stat_img,
            bg_img=bg_img,
            display_mode="z",
            cut_coords=z_coords,
            threshold=threshold,
            colorbar=True,
            cmap="autumn",
            vmax=vmax,
            annotate=True,
            draw_cross=False,
            title="Axial slices through top peaks",
            output_file=str(out_dir / "nilearn_peak_axial_z.png"),
        )

    make_surface_figures(stat_img, out_dir, title, threshold)
    make_top_cluster_figures(
        thresholded_nii,
        report_dir,
        cluster_table,
        out_dir,
        title,
        threshold,
        top_clusters,
        display_smoothing_fwhm,
    )


def main() -> None:
    args = parse_args()
    report_dir = args.report_dir.resolve()
    thresholded_nii = args.thresholded_nii or report_dir / "cross_run_thresholded_p001_clusterFWE05.nii"
    cluster_table_path = args.cluster_table or report_dir / "paper_cluster_table_p001_clusterFWE05.csv"
    out_dir = args.out_dir or report_dir / "nilearn_figures_aal"

    cluster_table = pd.read_csv(cluster_table_path)
    make_figures(
        thresholded_nii,
        report_dir,
        cluster_table,
        out_dir,
        args.title,
        args.threshold,
        args.top_clusters,
        args.display_smoothing_fwhm,
    )

    if args.skip_atlas:
        (out_dir / "README.txt").write_text(
            "\n".join(
                [
                    f"Input NIfTI: {thresholded_nii}",
                    f"Input cluster table: {cluster_table_path}",
                    "Atlas: skipped",
                    "Figures use the thresholded T-map; color intensity represents T value.",
                    "Statistical threshold of the input map: voxel p<0.001 uncorrected, cluster pFWE<0.05.",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"Wrote figures to: {out_dir}")
        return

    atlas_img_path, labels, atlas_name = load_label_table(args.atlas_img, args.atlas_labels)
    atlas_nii = nib.load(str(atlas_img_path))
    label_lookup = dict(zip(labels["index"].astype(int), labels["label"].astype(str)))

    aal_labels = []
    for row in cluster_table.itertuples(index=False):
        aal_labels.append(atlas_label_for_mni(atlas_nii, label_lookup, (row.peak_mni_x, row.peak_mni_y, row.peak_mni_z)))

    labeled = cluster_table.copy()
    labeled.insert(2, "aal_atlas", atlas_name)
    labeled.insert(3, "aal_label", aal_labels)
    labeled.to_csv(out_dir / "paper_cluster_table_with_aal_labels.csv", index=False)

    readme = out_dir / "README.txt"
    readme.write_text(
        "\n".join(
            [
                f"Input NIfTI: {thresholded_nii}",
                f"Input cluster table: {cluster_table_path}",
                f"Atlas: {atlas_name}",
                f"Atlas image: {atlas_img_path}",
                "Figures use the thresholded T-map; color intensity represents T value.",
                "Statistical threshold of the input map: voxel p<0.001 uncorrected, cluster pFWE<0.05.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Wrote figures and AAL-labeled table to: {out_dir}")


if __name__ == "__main__":
    main()
