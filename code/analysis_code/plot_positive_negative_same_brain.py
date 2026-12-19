#!/usr/bin/env python
"""Plot positive and negative SPM thresholded maps on the same brain."""

from __future__ import annotations

import argparse
import tempfile
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from matplotlib import colors as mcolors
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from nilearn import datasets, plotting, surface

from extract_spm_l2_cluster_results import (
    PROJECT_ROOT,
    ModulationOverlay,
    combine_png_grid,
    combine_png_grid_with_legend,
    export_plot_data,
    make_combined_glass_brain,
    make_combined_subcortical_axial,
    overlays_vmax,
    platform_path,
    save_t_reference_colorbar,
)


SIGNED_T_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "signed_t_balanced_red_blue",
    ["#2369a6", "#83bad6", "#f7f7f7", "#ee9a90", "#c9342d"],
)
SIGNED_T_DISPLAY_THRESHOLD_FRACTION = 0.12


DEFAULT_RESULT_DIR = (
    PROJECT_ROOT
    / "correct_analysis"
    / "analysis"
    / "results"
    / "label_l2pro_relax"
    / "smooth"
    / "singlemodu-glm-4mm"
    / "L2"
    / "derived_exports"
    / "across_texts_single"
    / "clusterFWE005"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--result-dir",
        type=Path,
        default=DEFAULT_RESULT_DIR,
        help="Directory containing spmT_0001/0002 thresholded images and figs/.",
    )
    parser.add_argument("--positive-img", type=Path, default=None)
    parser.add_argument("--negative-img", type=Path, default=None)
    parser.add_argument("--positive-label", default="Positive")
    parser.add_argument("--negative-label", default="Negative")
    parser.add_argument("--positive-color", default="#b86b5e")
    parser.add_argument("--negative-color", default="#5b84b1")
    parser.add_argument("--threshold", type=float, default=0.0)
    parser.add_argument("--dpi", type=int, default=220)
    parser.add_argument(
        "--prefix",
        default="positive_negative",
        help="Output filename prefix written under figs/.",
    )
    parser.add_argument(
        "--no-glass",
        action="store_true",
        help="Skip glass-brain output.",
    )
    parser.add_argument(
        "--no-subcortical",
        action="store_true",
        help="Skip axial subcortical output.",
    )
    parser.add_argument(
        "--export-plot-data",
        action="store_true",
        help="Also export positive/negative plot voxels under plot_data/.",
    )
    return parser.parse_args()


def load_nonzero_image(path: Path, label: str) -> nib.Nifti1Image:
    if not path.exists():
        raise FileNotFoundError(f"Missing {label} image: {path}")
    img = nib.load(platform_path(path))
    data = np.asanyarray(img.dataobj)
    if not np.any(np.isfinite(data) & (data != 0)):
        raise ValueError(f"{label} image has no nonzero voxels: {path}")
    return img


def make_discrete_surface_views(
    positive_img: nib.Nifti1Image,
    negative_img: nib.Nifti1Image,
    out_png: Path,
    title: str,
    threshold: float,
    dpi: int,
    surf_kind: str,
    positive_label: str,
    negative_label: str,
    positive_color: str,
    negative_color: str,
) -> None:
    fsaverage = datasets.fetch_surf_fsaverage(mesh="fsaverage5", data_dir=str(PROJECT_ROOT / ".nilearn_data"))
    mesh_by_kind = {
        "surface": {
            "left": fsaverage.pial_left,
            "right": fsaverage.pial_right,
        },
        "inflated": {
            "left": fsaverage.infl_left,
            "right": fsaverage.infl_right,
        },
    }
    if surf_kind not in mesh_by_kind:
        raise ValueError(f"Unsupported surface kind: {surf_kind}")

    label_maps: dict[str, np.ndarray] = {}
    for hemi in ("left", "right"):
        pial = fsaverage.pial_left if hemi == "left" else fsaverage.pial_right
        white = fsaverage.white_left if hemi == "left" else fsaverage.white_right
        pos = surface.vol_to_surf(positive_img, pial, inner_mesh=white)
        neg = surface.vol_to_surf(negative_img, pial, inner_mesh=white)
        pos = np.nan_to_num(np.asarray(pos, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
        neg = np.nan_to_num(np.asarray(neg, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)

        pos_mask = pos > threshold
        neg_mask = neg > threshold
        labels = np.zeros(pos.shape, dtype=float)
        labels[pos_mask] = 1.0
        labels[neg_mask] = 2.0
        labels[pos_mask & neg_mask] = 3.0
        label_maps[hemi] = labels

    overlap_color = "#7b3294"
    cmap = mcolors.ListedColormap([positive_color, negative_color, overlap_color])
    views = [
        ("left", "lateral", "Left lateral"),
        ("left", "medial", "Left medial"),
        ("right", "lateral", "Right lateral"),
        ("right", "medial", "Right medial"),
    ]
    legend = [(positive_label, positive_color), (negative_label, negative_color)]
    if any(np.any(labels == 3.0) for labels in label_maps.values()):
        legend.append(("Overlap", overlap_color))

    tmp_paths = []
    with tempfile.TemporaryDirectory() as tmpdir:
        for i, (hemi, view, label) in enumerate(views):
            tmp_png = Path(tmpdir) / f"{surf_kind}_{i}.png"
            plotting.plot_surf_stat_map(
                surf_mesh=mesh_by_kind[surf_kind][hemi],
                stat_map=label_maps[hemi],
                bg_map=fsaverage.sulc_left if hemi == "left" else fsaverage.sulc_right,
                hemi=hemi,
                view=view,
                threshold=0.5,
                cmap=cmap,
                colorbar=False,
                vmin=1,
                vmax=3,
                bg_on_data=False,
                title=label,
                output_file=platform_path(tmp_png),
            )
            tmp_paths.append(tmp_png)

        combine_png_grid_with_legend(tmp_paths, [v[-1] for v in views], out_png, title, dpi, legend)
    plt.close("all")


def make_signed_t_surface_views(
    positive_img: nib.Nifti1Image,
    negative_img: nib.Nifti1Image,
    out_png: Path,
    title: str,
    threshold: float,
    dpi: int,
    surf_kind: str,
) -> None:
    fsaverage = datasets.fetch_surf_fsaverage(mesh="fsaverage5", data_dir=str(PROJECT_ROOT / ".nilearn_data"))
    mesh_by_kind = {
        "surface": {
            "left": fsaverage.pial_left,
            "right": fsaverage.pial_right,
        },
        "inflated": {
            "left": fsaverage.infl_left,
            "right": fsaverage.infl_right,
        },
    }
    if surf_kind not in mesh_by_kind:
        raise ValueError(f"Unsupported surface kind: {surf_kind}")

    signed_maps: dict[str, np.ndarray] = {}
    vmax = 0.0
    for hemi in ("left", "right"):
        pial = fsaverage.pial_left if hemi == "left" else fsaverage.pial_right
        white = fsaverage.white_left if hemi == "left" else fsaverage.white_right
        pos = surface.vol_to_surf(positive_img, pial, inner_mesh=white)
        neg = surface.vol_to_surf(negative_img, pial, inner_mesh=white)
        pos = np.nan_to_num(np.asarray(pos, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
        neg = np.nan_to_num(np.asarray(neg, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)

        pos_mask = pos > threshold
        neg_mask = neg > threshold
        signed = np.zeros(pos.shape, dtype=float)
        signed[pos_mask] = pos[pos_mask]
        signed[neg_mask] = -neg[neg_mask]
        overlap = pos_mask & neg_mask
        signed[overlap] = pos[overlap] - neg[overlap]
        signed_maps[hemi] = signed
        if np.any(signed != 0):
            vmax = max(vmax, float(np.nanmax(np.abs(signed))))

    vmax = max(vmax, threshold + 0.01)
    display_threshold = max(threshold, vmax * SIGNED_T_DISPLAY_THRESHOLD_FRACTION)
    views = [
        ("left", "lateral"),
        ("left", "medial"),
        ("right", "lateral"),
        ("right", "medial"),
    ]

    with tempfile.TemporaryDirectory() as tmpdir:
        view_images: dict[tuple[str, str], np.ndarray] = {}
        for i, (hemi, view) in enumerate(views):
            tmp_png = Path(tmpdir) / f"{surf_kind}_signed_t_{i}.png"
            plotting.plot_surf_stat_map(
                surf_mesh=mesh_by_kind[surf_kind][hemi],
                stat_map=signed_maps[hemi],
                bg_map=fsaverage.sulc_left if hemi == "left" else fsaverage.sulc_right,
                hemi=hemi,
                view=view,
                threshold=max(display_threshold, 1e-12),
                cmap=SIGNED_T_CMAP,
                colorbar=False,
                symmetric_cbar=True,
                vmin=-vmax,
                vmax=vmax,
                alpha=1.0,
                bg_on_data=False,
                title="",
                output_file=platform_path(tmp_png),
            )
            view_images[(hemi, view)] = crop_white_margin(plt.imread(tmp_png), pad=12)

        fig = plt.figure(figsize=(12, 7.0), facecolor="white")
        grid = fig.add_gridspec(
            2,
            3,
            width_ratios=[1, 1, 0.045],
            height_ratios=[1, 1],
            wspace=0.02,
            hspace=0.18,
        )
        layout = [
            ("left", "lateral", 0, 0),
            ("left", "medial", 0, 1),
            ("right", "lateral", 1, 0),
            ("right", "medial", 1, 1),
        ]
        for hemi, view, row, col in layout:
            ax = fig.add_subplot(grid[row, col])
            ax.imshow(view_images[(hemi, view)])
            ax.axis("off")

        norm = mcolors.Normalize(vmin=-vmax, vmax=vmax)
        for row, label in ((0, "Left signed T"), (1, "Right signed T")):
            cax = fig.add_subplot(grid[row, 2])
            sm = plt.cm.ScalarMappable(norm=norm, cmap=SIGNED_T_CMAP)
            sm.set_array([])
            cbar = fig.colorbar(sm, cax=cax)
            cbar.set_ticks([-vmax, -vmax / 2, 0, vmax / 2, vmax])
            cbar.set_ticklabels([f"{-vmax:.1f}", f"{-vmax / 2:.1f}", "0", f"{vmax / 2:.1f}", f"{vmax:.1f}"])
            cbar.set_label(label, rotation=90)
            cbar.outline.set_linewidth(0.8)

        fig.text(0.015, 0.965, "A", fontsize=24, fontweight="bold", ha="left", va="top")
        fig.text(0.015, 0.485, "B", fontsize=24, fontweight="bold", ha="left", va="top")
        fig.savefig(platform_path(out_png), dpi=dpi, bbox_inches="tight")
        plt.close(fig)
    plt.close("all")


def compute_signed_surface_maps(
    positive_img: nib.Nifti1Image,
    negative_img: nib.Nifti1Image,
    threshold: float,
):
    fsaverage = datasets.fetch_surf_fsaverage(mesh="fsaverage5", data_dir=str(PROJECT_ROOT / ".nilearn_data"))
    signed_maps: dict[str, np.ndarray] = {}
    vmax = 0.0
    for hemi in ("left", "right"):
        pial = fsaverage.pial_left if hemi == "left" else fsaverage.pial_right
        white = fsaverage.white_left if hemi == "left" else fsaverage.white_right
        pos = surface.vol_to_surf(positive_img, pial, inner_mesh=white)
        neg = surface.vol_to_surf(negative_img, pial, inner_mesh=white)
        pos = np.nan_to_num(np.asarray(pos, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
        neg = np.nan_to_num(np.asarray(neg, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)

        pos_mask = pos > threshold
        neg_mask = neg > threshold
        signed = np.zeros(pos.shape, dtype=float)
        signed[pos_mask] = pos[pos_mask]
        signed[neg_mask] = -neg[neg_mask]
        overlap = pos_mask & neg_mask
        signed[overlap] = pos[overlap] - neg[overlap]
        signed_maps[hemi] = signed
        if np.any(signed != 0):
            vmax = max(vmax, float(np.nanmax(np.abs(signed))))

    return fsaverage, signed_maps, max(vmax, threshold + 0.01)


def crop_white_margin(img: np.ndarray, pad: int = 8) -> np.ndarray:
    rgb = img[..., :3]
    mask = np.any(rgb < 0.985, axis=2)
    if not np.any(mask):
        return img
    ys, xs = np.where(mask)
    y0 = max(int(ys.min()) - pad, 0)
    y1 = min(int(ys.max()) + pad + 1, img.shape[0])
    x0 = max(int(xs.min()) - pad, 0)
    x1 = min(int(xs.max()) + pad + 1, img.shape[1])
    return img[y0:y1, x0:x1]


def make_signed_t_surface_pair_view(
    positive_img: nib.Nifti1Image,
    negative_img: nib.Nifti1Image,
    out_png: Path,
    title: str,
    threshold: float,
    dpi: int,
    surf_kind: str,
    view: str,
) -> None:
    fsaverage, signed_maps, vmax = compute_signed_surface_maps(positive_img, negative_img, threshold)
    display_threshold = max(threshold, vmax * SIGNED_T_DISPLAY_THRESHOLD_FRACTION)
    mesh_by_kind = {
        "surface": {
            "left": fsaverage.pial_left,
            "right": fsaverage.pial_right,
        },
        "inflated": {
            "left": fsaverage.infl_left,
            "right": fsaverage.infl_right,
        },
    }
    if surf_kind not in mesh_by_kind:
        raise ValueError(f"Unsupported surface kind: {surf_kind}")

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_paths = []
        for hemi in ("left", "right"):
            tmp_png = Path(tmpdir) / f"{surf_kind}_{view}_{hemi}.png"
            plotting.plot_surf_stat_map(
                surf_mesh=mesh_by_kind[surf_kind][hemi],
                stat_map=signed_maps[hemi],
                bg_map=fsaverage.sulc_left if hemi == "left" else fsaverage.sulc_right,
                hemi=hemi,
                view=view,
                threshold=max(display_threshold, 1e-12),
                cmap=SIGNED_T_CMAP,
                colorbar=False,
                symmetric_cbar=True,
                vmin=-vmax,
                vmax=vmax,
                alpha=1.0,
                bg_on_data=False,
                title=f"{hemi.title()} {view}",
                output_file=platform_path(tmp_png),
            )
            tmp_paths.append(tmp_png)

        left_img = crop_white_margin(plt.imread(tmp_paths[0]))
        right_img = crop_white_margin(plt.imread(tmp_paths[1]))
        fig = plt.figure(figsize=(9.8, 3.8), facecolor="white")
        grid = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.06], wspace=0.0)
        axes = [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])]
        cax = fig.add_subplot(grid[0, 2])
        for ax, img in zip(axes, [left_img, right_img]):
            ax.imshow(img)
            ax.axis("off")

        norm = mcolors.Normalize(vmin=-vmax, vmax=vmax)
        sm = plt.cm.ScalarMappable(norm=norm, cmap=SIGNED_T_CMAP)
        sm.set_array([])
        cbar = fig.colorbar(sm, cax=cax)
        cbar.set_label("signed T", rotation=90)
        fig.suptitle(title, fontsize=16, y=0.98)
        fig.savefig(platform_path(out_png), dpi=dpi, bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    args = parse_args()
    result_dir = args.result_dir.resolve()
    fig_dir = result_dir / "figs"
    fig_dir.mkdir(parents=True, exist_ok=True)

    positive_path = args.positive_img or result_dir / "spmT_0001_voxel_0p001_unc_thresholded.nii.gz"
    negative_path = args.negative_img or result_dir / "spmT_0002_voxel_0p001_unc_thresholded.nii.gz"

    positive_img = load_nonzero_image(positive_path, "positive")
    negative_img = load_nonzero_image(negative_path, "negative")

    overlays = [
        ModulationOverlay(
            key="positive",
            label=args.positive_label,
            color=args.positive_color,
            significant_img=positive_img,
        ),
        ModulationOverlay(
            key="negative",
            label=args.negative_label,
            color=args.negative_color,
            significant_img=negative_img,
        ),
    ]

    title = "Positive and negative effects on the same brain"
    vmax = overlays_vmax(overlays, args.threshold)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        make_discrete_surface_views(
            positive_img,
            negative_img,
            fig_dir / f"{args.prefix}_surface.png",
            title,
            args.threshold,
            args.dpi,
            "surface",
            args.positive_label,
            args.negative_label,
            args.positive_color,
            args.negative_color,
        )
        make_discrete_surface_views(
            positive_img,
            negative_img,
            fig_dir / f"{args.prefix}_inflated.png",
            title,
            args.threshold,
            args.dpi,
            surf_kind="inflated",
            positive_label=args.positive_label,
            negative_label=args.negative_label,
            positive_color=args.positive_color,
            negative_color=args.negative_color,
        )
        make_signed_t_surface_views(
            positive_img,
            negative_img,
            fig_dir / f"{args.prefix}_signed_t_surface.png",
            "Positive and negative effects with signed T values",
            args.threshold,
            args.dpi,
            "surface",
        )
        make_signed_t_surface_views(
            positive_img,
            negative_img,
            fig_dir / f"{args.prefix}_signed_t_inflated.png",
            "Positive and negative effects with signed T values",
            args.threshold,
            args.dpi,
            "inflated",
        )
        if not args.no_glass:
            make_combined_glass_brain(
                overlays,
                fig_dir / f"{args.prefix}_glass.png",
                title,
                args.threshold,
                args.dpi,
            )
        if not args.no_subcortical:
            make_combined_subcortical_axial(
                overlays,
                fig_dir / f"{args.prefix}_subcortical_axial.png",
                title,
                args.threshold,
                args.dpi,
            )

    save_t_reference_colorbar(
        fig_dir / f"{args.prefix}_t_reference.png",
        "T reference",
        args.threshold,
        vmax,
        args.dpi,
    )

    if args.export_plot_data:
        plot_data_dir = result_dir / "plot_data"
        plot_data_dir.mkdir(parents=True, exist_ok=True)
        export_plot_data(positive_img, plot_data_dir, f"{args.prefix}_positive")
        export_plot_data(negative_img, plot_data_dir, f"{args.prefix}_negative")

    print(f"Wrote combined positive/negative figures to {fig_dir}")


if __name__ == "__main__":
    main()
