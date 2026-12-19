#!/usr/bin/env python
"""Extract and plot SPM second-level cluster results.

Default input:
  correct_analysis/analysis/results/label_l2pro_relax/glm/L2/
  read_modulation_across_texts_subject_contrast

What this script does:
  1. Reads SPM.mat for contrast names and residual degrees of freedom.
  2. Thresholds every spmT_*.nii at voxel-wise p < 0.01 uncorrected.
  3. Extracts suprathreshold clusters, peak MNI coordinates, peak t, and k.
  4. Labels peak coordinates with Harvard-Oxford first, then AAL if needed.
  5. By default, keeps all voxel-wise suprathreshold clusters.
     If cluster-level filtering is explicitly enabled, SPM-exported or
     GUI-exported cluster-level FWE tables are used to keep only
     pFWE-cluster < 0.05 clusters.
  6. Writes CSV, Excel, a pial-surface map PNG, and an inflated-brain PNG.

Important note for papers:
  SPM uses Random Field Theory and details from SPM.xVol to compute cluster
  pFWE. Nilearn/Python thresholding of an existing spmT image is useful for
  reproducible reporting support, but the formal pFWE-cluster values in a
  manuscript should be checked against the SPM Results table.
"""

from __future__ import annotations

import argparse
import math
import os
import re
import tempfile
import warnings
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".matplotlib_cache"))
os.environ.setdefault("NILEARN_DATA", str(PROJECT_ROOT / ".nilearn_data"))

import matplotlib

matplotlib.use("Agg")

from matplotlib import cm
from matplotlib import colors as mcolors
from matplotlib import patches as mpatches
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from nibabel.affines import apply_affine
from nilearn import datasets, image, plotting, surface
from scipy import ndimage, stats
from scipy.io import loadmat


DEFAULT_SPM_DIR = (
    PROJECT_ROOT
    / "correct_analysis"
    / "analysis"
    / "results"
    / "label_l2pro_relax"
    / "glm_results_spm11_allsen_noorder"
    / "L2"
    / "read_modulation_across_texts_subject_contrast"
)


OUTPUT_COLUMNS = [
    "Contrast",
    "Brain region",
    "Hemisphere",
    "MNI x",
    "MNI y",
    "MNI z",
    "Peak t",
    "k",
    "pFWE-cluster",
]


@dataclass
class Atlas:
    name: str
    img: nib.Nifti1Image
    labels: dict[int, str]


@dataclass
class ClusterMaps:
    thresholded_img: nib.Nifti1Image
    labels: np.ndarray


@dataclass
class ModulationOverlay:
    key: str
    label: str
    color: str
    significant_img: nib.Nifti1Image


@dataclass
class SignificantEntry:
    contrast_name: str
    significant_img: nib.Nifti1Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spm-dir", type=Path, default=DEFAULT_SPM_DIR)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument(
        "--combine-modulations",
        action="store_true",
        help="Combine all read_modulation*_across_texts_subject_contrast folders under the given L2 directory into two overlay figures.",
    )
    parser.add_argument(
        "--fast-combine",
        action="store_true",
        help="When used with --combine-modulations, skip per-modulation figure refresh and extra exports to speed up rendering.",
    )
    parser.add_argument("--voxel-p", type=float, default=0.001)
    parser.add_argument(
        "--use-cluster-pfwe",
        action="store_true",
        help="Use SPM / GUI cluster-level pFWE tables to keep only pFWE-cluster < 0.05 clusters.",
    )
    parser.add_argument(
        "--two-sided",
        action="store_true",
        help="Use two-sided p for the t threshold. SPM T-contrasts are usually one-sided.",
    )
    parser.add_argument(
        "--no-spm-exported-pfwe",
        action="store_true",
        help="Ignore existing report_p0p001_clusterp0p05_conXXXX SPM tables.",
    )
    parser.add_argument(
        "--include-uncorrected-clusters",
        action="store_true",
        help="Keep all voxel-wise p<0.001 clusters even when SPM pFWE values are available.",
    )
    parser.add_argument(
        "--cluster-threshold",
        type=int,
        default=10,
        help="Optional minimum cluster size in voxels for Python-only output.",
    )
    parser.add_argument("--dpi", type=int, default=220)
    return parser.parse_args()


def safe_name(text: str) -> str:
    text = re.sub(r"[^\w\-.]+", "_", str(text).strip())
    return text.strip("_") or "contrast"


def platform_path(path: Path) -> str:
    resolved = path.resolve()
    text = str(resolved).replace("/", "\\")
    if os.name == "nt" and not text.startswith("\\\\?\\"):
        return "\\\\?\\" + text
    return text


def save_nifti(img: nib.Nifti1Image, path: Path) -> None:
    img.to_filename(str(path))


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def shorten_if_needed(path: Path, fallback_name: str, limit: int = 245) -> Path:
    if os.name == "nt" and len(str(path.resolve())) >= limit:
        return path.with_name(fallback_name)
    return path


def choose_out_dir(spm_dir: Path, requested_out_dir: Path | None) -> Path:
    if requested_out_dir is not None:
        return requested_out_dir.resolve()

    default_out_dir = (spm_dir / "python_cluster_results").resolve()
    probe_file = default_out_dir / "spmT_0001_voxel_p001_unc_thresholded.nii.gz"
    if os.name == "nt" and len(str(probe_file)) >= 245:
        return (spm_dir / "pyres").resolve()
    return default_out_dir


def choose_combined_out_dir(root_dir: Path, requested_out_dir: Path | None) -> Path:
    if requested_out_dir is not None:
        return requested_out_dir.resolve()

    default_out_dir = (root_dir / "multi_modulation_overlay").resolve()
    probe_file = default_out_dir / "combined_inflated_brain.png"
    if os.name == "nt" and len(str(probe_file)) >= 245:
        return (root_dir / "mm_overlay").resolve()
    return default_out_dir


def choose_fig_dir(out_dir: Path, sample_name: str) -> Path:
    fig_dir = out_dir / "figures"
    if os.name == "nt" and len(str((fig_dir / sample_name).resolve())) >= 245:
        fig_dir = out_dir / "figs"
    fig_dir.mkdir(parents=True, exist_ok=True)
    return fig_dir


def iter_as_list(value):
    if isinstance(value, np.ndarray):
        return list(value.ravel())
    return [value]


def load_spm_metadata(spm_mat: Path, n_contrasts: int) -> tuple[list[str], float | None]:
    names = [f"spmT_{i:04d}" for i in range(1, n_contrasts + 1)]
    df = None
    if not spm_mat.exists():
        print(f"WARNING: SPM.mat not found: {spm_mat}. Using file names as contrast names.")
        return names, df

    try:
        mat = loadmat(spm_mat, squeeze_me=True, struct_as_record=False)
        spm = mat["SPM"]
        if hasattr(spm, "xCon"):
            for i, con in enumerate(iter_as_list(spm.xCon)[:n_contrasts]):
                name = getattr(con, "name", None)
                if name:
                    names[i] = str(name)
        if hasattr(spm, "xX") and hasattr(spm.xX, "erdf"):
            df = float(spm.xX.erdf)
    except Exception as exc:
        print(f"WARNING: Could not read SPM.mat structure ({exc}). Using file names as contrast names.")
    return names, df


def t_threshold_from_p(p_value: float, df: float | None, two_sided: bool) -> float:
    if df is None or not np.isfinite(df):
        raise ValueError("Residual degrees of freedom were not available in SPM.mat.")
    tail_p = p_value / 2.0 if two_sided else p_value
    return float(stats.t.isf(tail_p, df))


def mni_to_hemi(x: float) -> str:
    if x < 0:
        return "L"
    if x > 0:
        return "R"
    return "Midline"


def load_harvard_oxford_atlases() -> list[Atlas]:
    atlases: list[Atlas] = []
    for atlas_name in ["cort-maxprob-thr25-2mm", "sub-maxprob-thr25-2mm"]:
        fetched = datasets.fetch_atlas_harvard_oxford(atlas_name)
        labels = {i: label for i, label in enumerate(fetched.labels)}
        atlas_img = fetched.maps if hasattr(fetched.maps, "get_fdata") else nib.load(fetched.maps)
        atlases.append(Atlas(f"Harvard-Oxford {atlas_name}", atlas_img, labels))
    return atlases


def load_aal_atlas() -> list[Atlas]:
    fetched = datasets.fetch_atlas_aal(version="3v2")
    labels = {int(idx): label for idx, label in zip(fetched.indices, fetched.labels)}
    atlas_img = fetched.maps if hasattr(fetched.maps, "get_fdata") else nib.load(fetched.maps)
    return [Atlas("AAL 3v2", atlas_img, labels)]


def load_atlases() -> list[Atlas]:
    try:
        return load_harvard_oxford_atlases()
    except Exception as exc:
        print(f"WARNING: Harvard-Oxford atlas unavailable ({exc}). Trying AAL.")
    try:
        return load_aal_atlas()
    except Exception as exc:
        print(f"WARNING: AAL atlas unavailable ({exc}). Peak labels will be Unlabeled.")
        return []


def label_atlas_peak(atlases: list[Atlas], xyz: tuple[float, float, float]) -> str:
    for atlas in atlases:
        data = atlas.img.get_fdata()
        ijk = np.round(apply_affine(np.linalg.inv(atlas.img.affine), xyz)).astype(int)
        if np.any(ijk < 0) or np.any(ijk >= np.array(data.shape[:3])):
            continue
        value = int(round(float(data[tuple(ijk)])))
        label = atlas.labels.get(value, "")
        if value != 0 and label and label.lower() not in {"background", "unknown"}:
            return label
    return "Unlabeled"


def extract_clusters(
    spmt_path: Path,
    contrast_name: str,
    t_thr: float,
    atlases: list[Atlas],
    min_cluster_size: int,
) -> tuple[pd.DataFrame, ClusterMaps]:
    img = nib.load(str(spmt_path))
    data = np.asanyarray(img.dataobj, dtype=np.float64)
    data[~np.isfinite(data)] = 0.0
    threshold_mask = data > t_thr

    structure = ndimage.generate_binary_structure(rank=3, connectivity=3)
    labels, n_labels = ndimage.label(threshold_mask, structure=structure)
    thresholded_data = np.where(threshold_mask, data, 0.0).astype(np.float32)
    thresholded_img = nib.Nifti1Image(thresholded_data, img.affine, img.header)

    rows = []
    for cluster_id in range(1, n_labels + 1):
        cluster_mask = labels == cluster_id
        k_voxels = int(cluster_mask.sum())
        if k_voxels <= min_cluster_size:
            continue

        cluster_values = np.where(cluster_mask, data, -np.inf)
        peak_ijk = np.unravel_index(int(np.argmax(cluster_values)), data.shape)
        peak_t = float(data[peak_ijk])
        peak_xyz = tuple(float(v) for v in apply_affine(img.affine, peak_ijk))
        rows.append(
            {
                "Contrast": contrast_name,
                "Brain region": label_atlas_peak(atlases, peak_xyz),
                "Hemisphere": mni_to_hemi(peak_xyz[0]),
                "MNI x": round(peak_xyz[0], 1),
                "MNI y": round(peak_xyz[1], 1),
                "MNI z": round(peak_xyz[2], 1),
                "Peak t": peak_t,
                "k": k_voxels,
                "pFWE-cluster": np.nan,
                "_cluster_id": cluster_id,
            }
        )

    table = pd.DataFrame(rows)
    if not table.empty:
        table = table.sort_values(["Peak t", "k"], ascending=[False, False]).reset_index(drop=True)
    return table, ClusterMaps(thresholded_img=thresholded_img, labels=labels)


def find_spm_exported_table(spm_dir: Path, contrast_index: int) -> Path | None:
    report_dir = spm_dir / f"report_p0p001_clusterp0p05_con{contrast_index:04d}"
    for name in ["paper_cluster_table_p001_clusterFWE05.csv", "cross_run_clusters_p001_clusterFWE05.csv"]:
        path = report_dir / name
        if path.exists():
            return path
    return None


def find_gui_export_dirs(spm_dir: Path) -> list[Path]:
    candidates = list(
        sorted(spm_dir.parent.glob("*gui_p001_noextent_filtered_v8_aal3_clusterFWE05_only"))
    )
    derived_dir = spm_dir.parent / "derived_exports" / "across_texts_tables"
    if derived_dir.is_dir():
        candidates.append(derived_dir)
    return list(dict.fromkeys(path.resolve() for path in candidates))


def find_gui_filtered_peak_table(spm_dir: Path, contrast_index: int) -> Path | None:
    base_prefix = f"{spm_dir.name}_con{contrast_index:02d}_"
    for gui_dir in find_gui_export_dirs(spm_dir):
        peak_dir = gui_dir / "filtered_peak_tables"
        if not peak_dir.exists():
            continue
        matches = sorted(peak_dir.glob(f"{base_prefix}*filtered_clusterFWE05.csv"))
        if not matches:
            matches = sorted(peak_dir.glob(f"*{spm_dir.name}*con{contrast_index:02d}*filtered_clusterFWE05.csv"))
        if matches:
            return matches[0]
    return None


def find_gui_context_table(spm_dir: Path) -> Path | None:
    for gui_dir in find_gui_export_dirs(spm_dir):
        return gui_dir / "spm_p001_k0_gui_filtered_clusterFWE05_with_context.csv"
    return None


def find_raw_gui_table(spm_dir: Path, contrast_index: int) -> Path | None:
    base_prefix = f"{spm_dir.name}_con{contrast_index:02d}_"
    for gui_dir in find_gui_export_dirs(spm_dir):
        raw_dir = gui_dir / "raw_gui_tables"
        if not raw_dir.exists():
            continue
        matches = sorted(raw_dir.glob(f"{base_prefix}*gui_table.csv"))
        if not matches:
            matches = sorted(raw_dir.glob(f"*{spm_dir.name}*con{contrast_index:02d}*gui_table.csv"))
        if matches:
            return matches[0]
    return None


def find_subject_contrast_dirs(root_dir: Path) -> list[Path]:
    return sorted(
        p
        for p in root_dir.glob("read_modulation*_across_texts_subject_contrast")
        if p.is_dir()
    )


def normalize_spm_exported_table(path: Path, contrast_name: str) -> pd.DataFrame:
    table = pd.read_csv(platform_path(path))
    rename = {
        "brain_region": "Brain region",
        "hemisphere": "Hemisphere",
        "peak_mni_x": "MNI x",
        "peak_mni_y": "MNI y",
        "peak_mni_z": "MNI z",
        "peak_t": "Peak t",
        "k_voxels": "k",
        "cluster_p_FWE": "pFWE-cluster",
    }
    table = table.rename(columns=rename)
    if "k" not in table.columns and "cluster_k_voxels" in table.columns:
        table = table.rename(columns={"cluster_k_voxels": "k"})
    if "Contrast" not in table.columns:
        table["Contrast"] = contrast_name
    else:
        table["Contrast"] = contrast_name
    if "Hemisphere" not in table.columns:
        table["Hemisphere"] = table["MNI x"].apply(mni_to_hemi)
    for col in OUTPUT_COLUMNS:
        if col not in table.columns:
            table[col] = np.nan if col == "pFWE-cluster" else ""
    table = table[OUTPUT_COLUMNS].copy()
    table["pFWE-cluster"] = pd.to_numeric(table["pFWE-cluster"], errors="coerce")
    return table


def parse_mni_coord(text: str) -> tuple[float, float, float] | None:
    nums = re.findall(r"[-+]?\d*\.?\d+", str(text))
    if len(nums) < 3:
        return None
    return float(nums[0]), float(nums[1]), float(nums[2])


def normalize_gui_filtered_table(path: Path, contrast_name: str) -> pd.DataFrame:
    table = pd.read_csv(platform_path(path))
    if table.empty:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    xyz = table["mni_coord"].apply(parse_mni_coord)
    coords = pd.DataFrame(xyz.tolist(), columns=["MNI x", "MNI y", "MNI z"])
    out = pd.DataFrame(
        {
            "Contrast": contrast_name,
            "Brain region": table.get("brain_region", pd.Series([""] * len(table))),
            "Hemisphere": coords["MNI x"].apply(mni_to_hemi),
            "MNI x": coords["MNI x"],
            "MNI y": coords["MNI y"],
            "MNI z": coords["MNI z"],
            "Peak t": pd.to_numeric(table.get("t_value"), errors="coerce"),
            "k": np.nan,
            "pFWE-cluster": pd.to_numeric(table.get("p_cluster_FWEcorr"), errors="coerce"),
        }
    )
    return out.dropna(subset=["MNI x", "MNI y", "MNI z"]).reset_index(drop=True)


def normalize_gui_context_table(path: Path, spm_dir_name: str, contrast_index: int, contrast_name: str) -> pd.DataFrame:
    table = pd.read_csv(platform_path(path))
    if table.empty:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    subset = table.copy()
    if "pass_filter" in subset.columns:
        subset = subset[subset["pass_filter"].fillna(False).astype(bool)]
    if "result_dir" in subset.columns:
        subset = subset[subset["result_dir"].astype(str) == spm_dir_name]
    if "contrast_index" in subset.columns:
        subset = subset[pd.to_numeric(subset["contrast_index"], errors="coerce") == contrast_index]
    if subset.empty:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    out = pd.DataFrame(
        {
            "Contrast": contrast_name,
            "Brain region": subset.get("brain_region", pd.Series([""] * len(subset))),
            "Hemisphere": pd.to_numeric(subset.get("mni_x"), errors="coerce").apply(mni_to_hemi),
            "MNI x": pd.to_numeric(subset.get("mni_x"), errors="coerce"),
            "MNI y": pd.to_numeric(subset.get("mni_y"), errors="coerce"),
            "MNI z": pd.to_numeric(subset.get("mni_z"), errors="coerce"),
            "Peak t": pd.to_numeric(subset.get("t_value"), errors="coerce"),
            "k": pd.to_numeric(subset.get("cluster_k"), errors="coerce"),
            "pFWE-cluster": pd.to_numeric(subset.get("p_cluster_FWEcorr"), errors="coerce"),
        }
    )
    return out.dropna(subset=["MNI x", "MNI y", "MNI z"]).reset_index(drop=True)


def normalize_raw_gui_table(path: Path, contrast_name: str) -> pd.DataFrame:
    table = pd.read_csv(platform_path(path), header=None)
    if len(table) <= 2:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    data = table.iloc[2:].copy().reset_index(drop=True)
    data.columns = [
        "set_p",
        "set_c",
        "cluster_p_fwe",
        "cluster_p_fdr",
        "cluster_k",
        "cluster_p_unc",
        "peak_p_fwe",
        "peak_p_fdr",
        "peak_t",
        "peak_z",
        "peak_p_unc",
        "x",
        "y",
        "z",
    ]
    for col in ["cluster_p_fwe", "cluster_k", "peak_t", "peak_p_unc", "x", "y", "z"]:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    data["cluster_p_fwe"] = data["cluster_p_fwe"].ffill()
    data["cluster_k"] = data["cluster_k"].ffill()
    data = data.dropna(subset=["x", "y", "z", "peak_t"])
    data = data[data["cluster_p_fwe"] < 0.05].copy()
    if data.empty:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    out = pd.DataFrame(
        {
            "Contrast": contrast_name,
            "Brain region": "",
            "Hemisphere": data["x"].apply(mni_to_hemi),
            "MNI x": data["x"],
            "MNI y": data["y"],
            "MNI z": data["z"],
            "Peak t": data["peak_t"],
            "k": data["cluster_k"],
            "pFWE-cluster": data["cluster_p_fwe"],
        }
    )
    return out.reset_index(drop=True)


def modulation_label_from_paths(spm_dir: Path, gui_path: Path | None, contrast_names: list[str]) -> str:
    metadata_path = spm_dir / "modulation_metadata.txt"
    if metadata_path.exists():
        metadata: dict[str, str] = {}
        for line in metadata_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if "=" in line:
                key, value = line.split("=", 1)
                metadata[key.strip()] = value.strip()
        if metadata.get("modulationLabel"):
            return metadata["modulationLabel"]
        if metadata.get("modulationName"):
            return metadata["modulationName"]

    if gui_path is not None:
        stem = gui_path.stem
        stem = re.sub(r"^read_", "", stem)
        stem = re.sub(r"_across_texts_subject_contrast_con\d+_", " ", stem)
        stem = re.sub(r"_across_texts_(positive|negative)_filtered_clusterFWE05$", "", stem)
        stem = stem.replace("_", " ").strip()
        parts = stem.split()
        if len(parts) >= 2 and parts[0].lower() == parts[1].lower():
            stem = " ".join([parts[0], *parts[2:]])
        if stem.lower() == "modulation l2score":
            stem = "modulation (l2score)"
        return stem

    if contrast_names:
        label = contrast_names[0]
        label = re.sub(r"\s+across texts\s+(positive|negative)$", "", label, flags=re.IGNORECASE)
        return label.strip()

    return spm_dir.name


def apply_spm_pfwe_if_available(
    python_table: pd.DataFrame,
    spm_exported: pd.DataFrame | None,
    include_uncorrected: bool,
) -> pd.DataFrame:
    if spm_exported is None:
        return python_table

    significant = spm_exported[spm_exported["pFWE-cluster"] < 0.05].copy()
    if significant.empty:
        return significant
    if not include_uncorrected:
        return significant

    merged = python_table.copy()
    merged["SPM pFWE available"] = False
    for _, spm_row in significant.iterrows():
        xyz = spm_row[["MNI x", "MNI y", "MNI z"]].to_numpy(dtype=float)
        if merged.empty:
            break
        distances = np.sqrt(
            (merged["MNI x"].astype(float) - xyz[0]) ** 2
            + (merged["MNI y"].astype(float) - xyz[1]) ** 2
            + (merged["MNI z"].astype(float) - xyz[2]) ** 2
        )
        idx = distances.idxmin()
        if distances.loc[idx] <= 2.0 or int(merged.loc[idx, "k"]) == int(spm_row["k"]):
            merged.loc[idx, "pFWE-cluster"] = spm_row["pFWE-cluster"]
            merged.loc[idx, "SPM pFWE available"] = True
    return merged


def xyz_to_cluster_id(labels: np.ndarray, affine: np.ndarray, xyz: tuple[float, float, float]) -> int:
    ijk = np.round(apply_affine(np.linalg.inv(affine), xyz)).astype(int)
    if np.any(ijk < 0) or np.any(ijk >= np.array(labels.shape)):
        return 0
    label = int(labels[tuple(ijk)])
    if label:
        return label

    # GUI-exported peak coordinates can occasionally round to a boundary voxel.
    i0, j0, k0 = ijk.tolist()
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            for dk in (-1, 0, 1):
                probe = np.array([i0 + di, j0 + dj, k0 + dk], dtype=int)
                if np.any(probe < 0) or np.any(probe >= np.array(labels.shape)):
                    continue
                label = int(labels[tuple(probe)])
                if label:
                    return label
    return 0


def build_significant_cluster_img(
    cluster_maps: ClusterMaps,
    significant_coords: pd.DataFrame | None,
) -> nib.Nifti1Image | None:
    if significant_coords is None or significant_coords.empty:
        return None

    cluster_ids = set()
    for _, row in significant_coords.iterrows():
        xyz = (float(row["MNI x"]), float(row["MNI y"]), float(row["MNI z"]))
        cluster_id = xyz_to_cluster_id(cluster_maps.labels, cluster_maps.thresholded_img.affine, xyz)
        if cluster_id:
            cluster_ids.add(cluster_id)

    if not cluster_ids:
        return None

    data = np.asarray(cluster_maps.thresholded_img.get_fdata(), dtype=np.float32)
    mask = np.isin(cluster_maps.labels, sorted(cluster_ids))
    significant_data = np.where(mask, data, 0.0).astype(np.float32)
    return nib.Nifti1Image(significant_data, cluster_maps.thresholded_img.affine, cluster_maps.thresholded_img.header)


def union_significant_images(images: list[nib.Nifti1Image]) -> nib.Nifti1Image | None:
    if not images:
        return None
    base = images[0]
    merged = np.zeros(base.shape, dtype=np.float32)
    for img in images:
        merged = np.maximum(merged, np.asarray(img.get_fdata(), dtype=np.float32))
    return nib.Nifti1Image(merged, base.affine, base.header)


def direction_from_contrast_name(contrast_name: str) -> str:
    lowered = contrast_name.lower()
    if " negative" in lowered:
        return "negative"
    if " positive" in lowered:
        return "positive"
    return "unknown"


def binary_mask_img(stat_img: nib.Nifti1Image) -> nib.Nifti1Image:
    data = np.asarray(stat_img.get_fdata(), dtype=np.float32)
    mask = (data > 0).astype(np.uint8)
    return nib.Nifti1Image(mask, stat_img.affine, stat_img.header)


def voxel_table_from_img(stat_img: nib.Nifti1Image) -> pd.DataFrame:
    data = np.asarray(stat_img.get_fdata(), dtype=np.float32)
    ijk = np.argwhere(np.isfinite(data) & (data > 0))
    if ijk.size == 0:
        return pd.DataFrame(columns=["i", "j", "k", "MNI x", "MNI y", "MNI z", "t"])

    xyz = apply_affine(stat_img.affine, ijk)
    vals = data[ijk[:, 0], ijk[:, 1], ijk[:, 2]]
    return pd.DataFrame(
        {
            "i": ijk[:, 0].astype(int),
            "j": ijk[:, 1].astype(int),
            "k": ijk[:, 2].astype(int),
            "MNI x": np.round(xyz[:, 0], 2),
            "MNI y": np.round(xyz[:, 1], 2),
            "MNI z": np.round(xyz[:, 2], 2),
            "t": vals.astype(float),
        }
    )


def export_plot_data(stat_img: nib.Nifti1Image, out_dir: Path, prefix: str) -> None:
    ensure_dir(out_dir)
    stat_path = shorten_if_needed(out_dir / f"{prefix}_plot_stat.nii.gz", "plot_stat.nii.gz")
    mask_path = shorten_if_needed(out_dir / f"{prefix}_plot_mask.nii.gz", "plot_mask.nii.gz")
    voxels_path = shorten_if_needed(out_dir / f"{prefix}_plot_voxels.csv", "plot_voxels.csv")
    summary_path = shorten_if_needed(out_dir / f"{prefix}_plot_summary.txt", "plot_summary.txt")

    save_nifti(stat_img, stat_path)
    save_nifti(binary_mask_img(stat_img), mask_path)
    voxel_df = voxel_table_from_img(stat_img)
    voxel_df.to_csv(platform_path(voxels_path), index=False, encoding="utf-8-sig")

    lines = [
        f"nonzero_voxels={len(voxel_df)}",
        f"stat_file={stat_path.name}",
        f"mask_file={mask_path.name}",
        f"voxel_table={voxels_path.name}",
    ]
    with open(platform_path(summary_path), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def finite_vmax(img: nib.Nifti1Image) -> float:
    data = np.asarray(img.get_fdata(), dtype=float)
    vals = data[np.isfinite(data) & (data > 0)]
    if vals.size == 0:
        return 1.0
    return float(np.nanpercentile(vals, 99.5))


def overlays_vmax(overlays: list[ModulationOverlay], t_thr: float) -> float:
    if not overlays:
        return max(1.0, t_thr)
    return max(max(finite_vmax(overlay.significant_img) for overlay in overlays), t_thr + 0.01)


def combine_png_grid(image_paths: list[Path], labels: list[str], out_path: Path, title: str, dpi: int) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), facecolor="white")
    for ax, path, label in zip(axes.ravel(), image_paths, labels):
        ax.imshow(plt.imread(path))
        ax.set_title(label, fontsize=11)
        ax.axis("off")
    fig.suptitle(title, fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(platform_path(out_path), dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def combine_png_grid_with_legend(
    image_paths: list[Path],
    labels: list[str],
    out_path: Path,
    title: str,
    dpi: int,
    legend_items: list[tuple[str, str]],
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), facecolor="white")
    for ax, path, label in zip(axes.ravel(), image_paths, labels):
        ax.imshow(plt.imread(path))
        ax.set_title(label, fontsize=11)
        ax.axis("off")

    handles = [mpatches.Patch(color=color, label=label) for label, color in legend_items]
    fig.legend(handles=handles, loc="lower center", ncol=min(3, max(1, len(handles))), frameon=False, fontsize=10)
    fig.suptitle(title, fontsize=13)
    fig.tight_layout(rect=[0, 0.08, 1, 0.94])
    fig.savefig(platform_path(out_path), dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def save_png_with_legend(
    image_path: Path,
    out_path: Path,
    title: str,
    dpi: int,
    legend_items: list[tuple[str, str]],
) -> None:
    fig, ax = plt.subplots(figsize=(10, 7), facecolor="white")
    ax.imshow(plt.imread(image_path))
    ax.axis("off")
    handles = [mpatches.Patch(color=color, label=label) for label, color in legend_items]
    fig.legend(handles=handles, loc="lower center", ncol=min(3, max(1, len(handles))), frameon=False, fontsize=10)
    fig.suptitle(title, fontsize=13)
    fig.tight_layout(rect=[0, 0.08, 1, 0.95])
    fig.savefig(platform_path(out_path), dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def save_t_reference_colorbar(out_path: Path, title: str, vmin: float, vmax: float, dpi: int) -> None:
    fig, ax = plt.subplots(figsize=(2.2, 5.5), facecolor="white")
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
    sm = cm.ScalarMappable(norm=norm, cmap=cm.Greys)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=ax)
    cbar.set_label("T value", rotation=90)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(platform_path(out_path), dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def make_surface_views(
    stat_img: nib.Nifti1Image,
    out_png: Path,
    title: str,
    t_thr: float,
    dpi: int,
    surf_kind: str,
) -> None:
    try:
        fsaverage = datasets.fetch_surf_fsaverage(mesh="fsaverage5", data_dir=str(PROJECT_ROOT / ".nilearn_data"))
        raw_textures = {
            "left": surface.vol_to_surf(stat_img, fsaverage.pial_left, inner_mesh=fsaverage.white_left),
            "right": surface.vol_to_surf(stat_img, fsaverage.pial_right, inner_mesh=fsaverage.white_right),
        }
        textures = {}
        for hemi, texture in raw_textures.items():
            texture = np.nan_to_num(np.asarray(texture, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
            textures[hemi] = np.where(texture > t_thr, texture, 0.0)
        vmax = max(finite_vmax(stat_img), t_thr + 0.01)
        display_threshold = 1e-12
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
        views = [
            ("left", "lateral", "Left lateral"),
            ("left", "medial", "Left medial"),
            ("right", "lateral", "Right lateral"),
            ("right", "medial", "Right medial"),
        ]
        tmp_paths = []
        with tempfile.TemporaryDirectory() as tmpdir:
            for i, (hemi, view, label) in enumerate(views):
                tmp_png = Path(tmpdir) / f"surf_{i}.png"
                plotting.plot_surf_stat_map(
                    surf_mesh=mesh_by_kind[surf_kind][hemi],
                    stat_map=textures[hemi],
                    bg_map=fsaverage.sulc_left if hemi == "left" else fsaverage.sulc_right,
                    hemi=hemi,
                    view=view,
                    threshold=display_threshold,
                    cmap="autumn",
                    colorbar=True,
                    vmin=0,
                    vmax=vmax,
                    bg_on_data=False,
                    title=label,
                    output_file=platform_path(tmp_png),
                )
                tmp_paths.append(tmp_png)
            combine_png_grid(tmp_paths, [v[-1] for v in views], out_png, title, dpi)
    except Exception as exc:
        print(f"WARNING: {surf_kind} plotting failed for {title}: {exc}")


def make_combined_surface_views(
    overlays: list[ModulationOverlay],
    out_png: Path,
    title: str,
    t_thr: float,
    dpi: int,
    surf_kind: str,
) -> None:
    if not overlays:
        return

    try:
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

        raw_scores: dict[str, list[np.ndarray]] = {"left": [], "right": []}
        for overlay in overlays:
            left = surface.vol_to_surf(overlay.significant_img, fsaverage.pial_left, inner_mesh=fsaverage.white_left)
            right = surface.vol_to_surf(overlay.significant_img, fsaverage.pial_right, inner_mesh=fsaverage.white_right)
            for hemi, texture in {"left": left, "right": right}.items():
                texture = np.nan_to_num(np.asarray(texture, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
                raw_scores[hemi].append(np.where(texture > t_thr, texture, 0.0))

        views = [
            ("left", "lateral", "Left lateral"),
            ("left", "medial", "Left medial"),
            ("right", "lateral", "Right lateral"),
            ("right", "medial", "Right medial"),
        ]
        tmp_paths = []
        with tempfile.TemporaryDirectory() as tmpdir:
            for i, (hemi, view, label) in enumerate(views):
                tmp_png = Path(tmpdir) / f"surf_{i}.png"
                fig = plt.figure(figsize=(4.5, 4.5), facecolor="white")
                ax = fig.add_subplot(111, projection="3d")
                plotting.plot_surf(
                    surf_mesh=mesh_by_kind[surf_kind][hemi],
                    surf_map=None,
                    bg_map=fsaverage.sulc_left if hemi == "left" else fsaverage.sulc_right,
                    hemi=hemi,
                    view=view,
                    colorbar=False,
                    bg_on_data=True,
                    title=label,
                    axes=ax,
                    figure=fig,
                )
                for overlay, surf_map in zip(overlays, raw_scores[hemi]):
                    if np.any(surf_map > 0):
                        plotting.plot_surf(
                            surf_mesh=mesh_by_kind[surf_kind][hemi],
                            surf_map=surf_map,
                            bg_map=fsaverage.sulc_left if hemi == "left" else fsaverage.sulc_right,
                            hemi=hemi,
                            view=view,
                            cmap=single_color_cmap(overlay.color),
                            colorbar=False,
                            threshold=1e-12,
                            alpha=0.82,
                            bg_on_data=True,
                            axes=ax,
                            figure=fig,
                        )
                fig.savefig(platform_path(tmp_png), dpi=dpi, bbox_inches="tight")
                plt.close(fig)
                tmp_paths.append(tmp_png)

            combine_png_grid_with_legend(
                tmp_paths,
                [v[-1] for v in views],
                out_png,
                title,
                dpi,
                [(overlay.label, overlay.color) for overlay in overlays],
            )
    except Exception as exc:
        print(f"WARNING: combined {surf_kind} plotting failed for {title}: {exc}")


def single_color_cmap(color: str):
    rgba = mcolors.to_rgba(color)
    return mcolors.LinearSegmentedColormap.from_list(
        f"overlay_{color}",
        [
            (0.0, (1, 1, 1, 0.0)),
            (0.35, (rgba[0], rgba[1], rgba[2], 0.55)),
            (1.0, (rgba[0], rgba[1], rgba[2], 1.0)),
        ],
    )


def make_combined_glass_brain(
    overlays: list[ModulationOverlay],
    out_png: Path,
    title: str,
    t_thr: float,
    dpi: int,
) -> None:
    if not overlays:
        return

    try:
        base_img = overlays[0].significant_img
        zero_data = np.zeros(base_img.shape, dtype=np.float32)
        zero_img = nib.Nifti1Image(zero_data, base_img.affine, base_img.header)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_png = Path(tmpdir) / "glass.png"
            display = plotting.plot_glass_brain(
                zero_img,
                display_mode="lyrz",
                colorbar=False,
                plot_abs=False,
                black_bg=False,
                title=title,
            )
            for overlay in overlays:
                display.add_overlay(
                    overlay.significant_img,
                    threshold=t_thr,
                    colorbar=False,
                    cmap=single_color_cmap(overlay.color),
                )
            display.savefig(platform_path(tmp_png), dpi=dpi)
            display.close()
            save_png_with_legend(
                tmp_png,
                out_png,
                title,
                dpi,
                [(overlay.label, overlay.color) for overlay in overlays],
            )
    except Exception as exc:
        print(f"WARNING: combined glass brain plotting failed for {title}: {exc}")
def make_subcortical_axial(
    stat_img: nib.Nifti1Image,
    out_png: Path,
    title: str,
    t_thr: float,
    dpi: int,
) -> None:
    """Axial slices z=-28..+16 to show subcortical activations."""
    try:
        from nilearn import datasets as nlds
        bg = nlds.load_mni152_template(resolution=2)
        display = plotting.plot_stat_map(
            stat_img,
            bg_img=bg,
            display_mode="z",
            cut_coords=list(range(-28, 20, 6)),  # z=-28,-22,...,+16
            threshold=t_thr,
            colorbar=True,
            cmap="autumn",
            black_bg=False,
            title=title,
        )
        display.savefig(platform_path(out_png), dpi=dpi)
        display.close()
    except Exception as exc:
        print(f"WARNING: subcortical axial plot failed for {title}: {exc}")


def make_combined_subcortical_axial(
    overlays: list[ModulationOverlay],
    out_png: Path,
    title: str,
    t_thr: float,
    dpi: int,
) -> None:
    """Axial slices for combined modulation overlays."""
    if not overlays:
        return
    try:
        from nilearn import datasets as nlds
        bg = nlds.load_mni152_template(resolution=2)

        # 合并所有 overlay 为单张图（分 subplot 按行排列）
        n = len(overlays)
        fig, axes = plt.subplots(n, 1, figsize=(16, 2.5 * n), facecolor="white")
        if n == 1:
            axes = [axes]

        for ax, overlay in zip(axes, overlays):
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp_png = Path(tmpdir) / "axial.png"
                display = plotting.plot_stat_map(
                    overlay.significant_img,
                    bg_img=bg,
                    display_mode="z",
                    cut_coords=list(range(-28, 20, 6)),
                    threshold=t_thr,
                    colorbar=True,
                    cmap="autumn",
                    black_bg=False,
                    title=overlay.label,
                )
                display.savefig(platform_path(tmp_png), dpi=dpi)
                display.close()
                ax.imshow(plt.imread(tmp_png))
                ax.axis("off")

        fig.suptitle(title, fontsize=13)
        fig.tight_layout()
        fig.savefig(platform_path(out_png), dpi=dpi, bbox_inches="tight")
        plt.close(fig)
    except Exception as exc:
        print(f"WARNING: combined subcortical axial failed for {title}: {exc}")

def write_notes(
    out_dir: Path,
    df: float | None,
    t_thr: float | None,
    used_spm_pfwe: bool,
    two_sided: bool,
    voxel_p: float,
    use_cluster_pfwe: bool,
) -> None:
    note = out_dir / "SPM_cluster_results_README.txt"
    p_tail = "two-sided" if two_sided else "one-sided"
    lines = [
        "SPM second-level cluster extraction notes",
        "",
        f"Voxel threshold: p < {voxel_p:g} uncorrected ({p_tail}).",
        f"Residual df from SPM.mat: {df if df is not None else 'unavailable'}.",
        f"T threshold: {t_thr if t_thr is not None else 'unavailable'}.",
        "Cluster size k is reported in voxels.",
        f"Cluster-level FWE < 0.05 required for plots: {use_cluster_pfwe}.",
        "",
        "pFWE-cluster note:",
        "SPM's cluster-level pFWE uses Random Field Theory and SPM.xVol fields.",
        "This script does not exactly reimplement SPM RFT correction from the t-map alone.",
        "Cluster-level pFWE filtering is used only when explicitly enabled.",
        "Otherwise, plots and tables are based only on the voxel-wise thresholded t map,",
        "and pFWE-cluster is left blank/NaN.",
        "For formal manuscript tables, check pFWE-cluster against the SPM Results table.",
        "",
        f"Used SPM-exported pFWE tables: {used_spm_pfwe}.",
    ]
    with open(platform_path(note), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def process_spm_dir(
    spm_dir: Path,
    out_dir: Path,
    fig_dir: Path,
    voxel_p: float,
    t_thr: float,
    atlases: list[Atlas],
    include_uncorrected: bool,
    no_spm_exported_pfwe: bool,
    use_cluster_pfwe: bool,
    dpi: int,
    min_cluster_size: int,
    write_figures: bool,
    fallback_to_thresholded_for_plot: bool,
) -> tuple[pd.DataFrame, bool, list[str], list[SignificantEntry], Path | None]:
    spmt_paths = sorted(spm_dir.glob("spmT_*.nii"))
    if not spmt_paths:
        raise FileNotFoundError(f"No spmT_*.nii files found in {spm_dir}")

    contrast_names, _ = load_spm_metadata(spm_dir / "SPM.mat", len(spmt_paths))
    all_tables = []
    used_spm_pfwe = False
    significant_entries: list[SignificantEntry] = []
    first_gui_path: Path | None = None
    plot_data_dir = ensure_dir(shorten_if_needed(out_dir / "plot_data", "pd"))

    for idx, spmt_path in enumerate(spmt_paths, start=1):
        contrast_name = contrast_names[idx - 1] if idx - 1 < len(contrast_names) else spmt_path.stem
        print(f"Processing {spm_dir.name} / {spmt_path.name}: {contrast_name}")

        python_table, cluster_maps = extract_clusters(
            spmt_path=spmt_path,
            contrast_name=contrast_name,
            t_thr=t_thr,
            atlases=atlases,
            min_cluster_size=min_cluster_size,
        )
        p_tag = safe_name(str(voxel_p).replace(".", "p"))
        threshold_name = f"{spmt_path.stem}_voxel_{p_tag}_unc_thresholded.nii.gz"
        if os.name == "nt" and len(str((out_dir / threshold_name).resolve())) >= 245:
            threshold_name = f"{spmt_path.stem}_thr.nii.gz"
        save_nifti(cluster_maps.thresholded_img, out_dir / threshold_name)

        spm_exported = None
        gui_filtered = None
        gui_context = None
        raw_gui = None
        if use_cluster_pfwe and not no_spm_exported_pfwe:
            exported_path = find_spm_exported_table(spm_dir, idx)
            if exported_path is not None:
                spm_exported = normalize_spm_exported_table(exported_path, contrast_name)
                used_spm_pfwe = True
                print(f"  Using SPM-exported cluster pFWE table: {exported_path.name}")
            else:
                raw_gui_path = find_raw_gui_table(spm_dir, idx)
                if raw_gui_path is not None:
                    if first_gui_path is None:
                        first_gui_path = raw_gui_path
                    try:
                        raw_gui = normalize_raw_gui_table(raw_gui_path, contrast_name)
                    except FileNotFoundError:
                        raw_gui = None
                    if raw_gui is not None and not raw_gui.empty:
                        used_spm_pfwe = True
                        print(f"  Using raw GUI table: {raw_gui_path.name}")
                if raw_gui is None or raw_gui.empty:
                    context_path = find_gui_context_table(spm_dir)
                    if context_path is not None:
                        if first_gui_path is None:
                            first_gui_path = context_path
                        try:
                            gui_context = normalize_gui_context_table(context_path, spm_dir.name, idx, contrast_name)
                        except FileNotFoundError:
                            gui_context = None
                        if gui_context is not None and not gui_context.empty:
                            used_spm_pfwe = True
                            print(f"  Using GUI context table: {context_path.name}")
                if (raw_gui is None or raw_gui.empty) and (gui_context is None or gui_context.empty):
                    gui_path = find_gui_filtered_peak_table(spm_dir, idx)
                    if gui_path is not None:
                        if first_gui_path is None:
                            first_gui_path = gui_path
                        gui_filtered = normalize_gui_filtered_table(gui_path, contrast_name)
                        used_spm_pfwe = True
                        print(f"  Using GUI filtered cluster table: {gui_path.name}")
                    else:
                        print("  No SPM or GUI cluster pFWE table found; pFWE-cluster will be NaN.")
                elif raw_gui is not None and not raw_gui.empty:
                    gui_filtered = raw_gui
                else:
                    gui_filtered = gui_context

        if use_cluster_pfwe:
            result_table = apply_spm_pfwe_if_available(
                python_table=python_table,
                spm_exported=spm_exported,
                include_uncorrected=include_uncorrected,
            )
            if spm_exported is None and gui_filtered is not None:
                result_table = gui_filtered.copy()
        else:
            result_table = python_table.copy()
        if not result_table.empty:
            all_tables.append(result_table)

        if use_cluster_pfwe:
            significant_source = spm_exported if spm_exported is not None else gui_filtered
            significant_img = build_significant_cluster_img(cluster_maps, significant_source)
            if significant_img is None and fallback_to_thresholded_for_plot:
                significant_img = cluster_maps.thresholded_img
        else:
            significant_img = cluster_maps.thresholded_img
        if significant_img is not None:
            significant_entries.append(SignificantEntry(contrast_name=contrast_name, significant_img=significant_img))
            export_plot_data(significant_img, plot_data_dir, f"con{idx:04d}_{safe_name(contrast_name)}")

        if write_figures and significant_img is not None:
            if use_cluster_pfwe:
                plot_title = f"{contrast_name} (voxel p<{voxel_p:.3g} unc, cluster FWE<0.05, T>{t_thr:.2f})"
            else:
                plot_title = f"{contrast_name} (voxel p<{voxel_p:.3g} unc, T>{t_thr:.2f})"
            prefix = f"con{idx:04d}_{safe_name(contrast_name)}"
            surface_name = f"{prefix}_surface_map.png"
            inflated_name = f"{prefix}_inflated_brain.png"
            if os.name == "nt":
                if len(str((fig_dir / surface_name).resolve())) >= 245:
                    surface_name = f"con{idx:04d}_surface.png"
                if len(str((fig_dir / inflated_name).resolve())) >= 245:
                    inflated_name = f"con{idx:04d}_inflated.png"
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                make_surface_views(
                    significant_img,
                    fig_dir / surface_name,
                    plot_title,
                    t_thr,
                    dpi,
                    surf_kind="surface",
                )
                make_surface_views(
                    significant_img,
                    fig_dir / inflated_name,
                    plot_title,
                    t_thr,
                    dpi,
                    surf_kind="inflated",
                )
                make_subcortical_axial(
                    significant_img,
                    fig_dir / inflated_name.replace("inflated_brain", "subcortical_axial"),
                    plot_title,
                    t_thr,
                    dpi,
                )
                

    if all_tables:
        final_table = pd.concat(all_tables, ignore_index=True)
        final_table = final_table[[c for c in OUTPUT_COLUMNS if c in final_table.columns]]
        final_table = final_table.sort_values(["Contrast", "Peak t", "k"], ascending=[True, False, False])
    else:
        final_table = pd.DataFrame(columns=OUTPUT_COLUMNS)

    return final_table, used_spm_pfwe, contrast_names, significant_entries, first_gui_path


def run_single_dir(args: argparse.Namespace) -> None:
    spm_dir = args.spm_dir.resolve()
    out_dir = choose_out_dir(spm_dir, args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = choose_fig_dir(out_dir, "con0001_modulation_across_texts_positive_inflated_brain.png")

    spmt_paths = sorted(spm_dir.glob("spmT_*.nii"))
    if not spmt_paths:
        raise FileNotFoundError(f"No spmT_*.nii files found in {spm_dir}")

    contrast_names, df = load_spm_metadata(spm_dir / "SPM.mat", len(spmt_paths))
    t_thr = t_threshold_from_p(args.voxel_p, df, args.two_sided)
    atlases = load_atlases()

    print(f"Input SPM dir: {spm_dir}")
    print(f"Output dir: {out_dir}")
    print(f"df = {df:.4g}; voxel p = {args.voxel_p}; t threshold = {t_thr:.4f}")
    print(f"Atlas source: {', '.join(a.name for a in atlases) if atlases else 'none'}")

    final_table, used_spm_pfwe, _, _, _ = process_spm_dir(
        spm_dir=spm_dir,
        out_dir=out_dir,
        fig_dir=fig_dir,
        voxel_p=args.voxel_p,
        t_thr=t_thr,
        atlases=atlases,
        include_uncorrected=args.include_uncorrected_clusters,
        no_spm_exported_pfwe=args.no_spm_exported_pfwe,
        use_cluster_pfwe=args.use_cluster_pfwe,
        dpi=args.dpi,
        min_cluster_size=args.cluster_threshold,
        write_figures=True,
        fallback_to_thresholded_for_plot=not args.use_cluster_pfwe,
    )

    csv_path = out_dir / "SPM_cluster_results.csv"
    xlsx_path = out_dir / "SPM_cluster_results.xlsx"
    final_table.to_csv(platform_path(csv_path), index=False, encoding="utf-8-sig")
    final_table.to_excel(platform_path(xlsx_path), index=False)
    write_notes(out_dir, df, t_thr, used_spm_pfwe, args.two_sided, args.voxel_p, args.use_cluster_pfwe)

    print(f"Done. Wrote {csv_path}")
    print(f"Done. Wrote {xlsx_path}")
    print(f"Figures are in {fig_dir}")


def run_combined_modulations(args: argparse.Namespace) -> None:
    root_dir = args.spm_dir.resolve()
    subject_dirs = find_subject_contrast_dirs(root_dir)
    if not subject_dirs:
        raise FileNotFoundError(f"No read_modulation*_across_texts_subject_contrast folders found in {root_dir}")

    sample_spmt_paths = sorted(subject_dirs[0].glob("spmT_*.nii"))
    if not sample_spmt_paths:
        raise FileNotFoundError(f"No spmT_*.nii files found in {subject_dirs[0]}")
    _, df = load_spm_metadata(subject_dirs[0] / "SPM.mat", len(sample_spmt_paths))
    t_thr = t_threshold_from_p(args.voxel_p, df, args.two_sided)
    atlases = load_atlases()

    out_dir = choose_combined_out_dir(root_dir, args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = choose_fig_dir(out_dir, "combined_inflated_brain.png")
    plot_data_dir = ensure_dir(shorten_if_needed(out_dir / "plot_data", "pd"))

    print(f"Combined modulation root: {root_dir}")
    print(f"Output dir: {out_dir}")
    print(f"df = {df:.4g}; voxel p = {args.voxel_p}; t threshold = {t_thr:.4f}")
    print(f"Atlas source: {', '.join(a.name for a in atlases) if atlases else 'none'}")

    palette = ["#ff3b30", "#00a6d6", "#ff9f0a", "#5856d6", "#34c759", "#ff2d55", "#8e5a2b", "#af52de"]
    overlays: list[ModulationOverlay] = []
    summary_rows = []
    refresh_individuals = not args.fast_combine
    export_combined_plot_data = not args.fast_combine

    for i, subject_dir in enumerate(subject_dirs):
        tmp_out_dir = choose_out_dir(subject_dir, None)
        tmp_out_dir.mkdir(parents=True, exist_ok=True)
        tmp_fig_dir = choose_fig_dir(tmp_out_dir, "con0001_inflated.png")

        final_table, used_pfwe, contrast_names, significant_entries, first_gui_path = process_spm_dir(
            spm_dir=subject_dir,
            out_dir=tmp_out_dir,
            fig_dir=tmp_fig_dir,
            voxel_p=args.voxel_p,
            t_thr=t_thr,
            atlases=atlases,
            include_uncorrected=args.include_uncorrected_clusters,
            no_spm_exported_pfwe=args.no_spm_exported_pfwe,
            use_cluster_pfwe=args.use_cluster_pfwe,
            dpi=args.dpi,
            min_cluster_size=args.cluster_threshold,
            write_figures=refresh_individuals,
            fallback_to_thresholded_for_plot=not args.use_cluster_pfwe,
        )
        label = modulation_label_from_paths(subject_dir, first_gui_path, contrast_names)
        direction_groups: dict[str, list[nib.Nifti1Image]] = {"positive": [], "negative": []}
        for entry in significant_entries:
            direction = direction_from_contrast_name(entry.contrast_name)
            if direction in direction_groups:
                direction_groups[direction].append(entry.significant_img)

        for direction, images in direction_groups.items():
            union_img = union_significant_images(images)
            if union_img is None:
                continue
            if export_combined_plot_data:
                export_plot_data(union_img, plot_data_dir, f"{safe_name(subject_dir.name)}_{direction}")
            overlays.append(
                ModulationOverlay(
                    key=f"{subject_dir.name}_{direction}",
                    label=f"{label} {direction}",
                    color=palette[i % len(palette)],
                    significant_img=union_img,
                )
            )
        summary_rows.append(
            {
                "modulation_dir": subject_dir.name,
                "modulation_label": label,
                "color": palette[i % len(palette)],
                "n_rows": int(len(final_table)),
                "used_cluster_pfwe_table": bool(used_pfwe),
            }
        )

    if not overlays:
        summary_df = pd.DataFrame(summary_rows)
        summary_path = out_dir / "combined_modulation_legend.csv"
        summary_df.to_csv(platform_path(summary_path), index=False, encoding="utf-8-sig")
        empty_path = out_dir / "NO_SIGNIFICANT_CLUSTERS.txt"
        empty_path.write_text(
            "No clusters survived voxel p < "
            f"{args.voxel_p:g} uncorrected and cluster-level FWE < 0.05.\n",
            encoding="utf-8",
        )
        write_notes(
            out_dir,
            df,
            t_thr,
            True,
            args.two_sided,
            args.voxel_p,
            args.use_cluster_pfwe,
        )
        print(f"No corrected modulation overlays. Wrote {empty_path}")
        return

    for direction in ("positive", "negative"):
        direction_overlays = [overlay for overlay in overlays if overlay.label.endswith(direction)]
        if not direction_overlays:
            continue
        direction_union = union_significant_images([overlay.significant_img for overlay in direction_overlays])
        if direction_union is not None and export_combined_plot_data:
            export_plot_data(direction_union, plot_data_dir, f"{direction}_combined")

        surface_name = f"{direction}_surface_map.png"
        inflated_name = f"{direction}_inflated_brain.png"
        glass_name = f"{direction}_glass_brain.png"
        if os.name == "nt":
            if len(str((fig_dir / surface_name).resolve())) >= 245:
                surface_name = f"{direction}_surface.png"
            if len(str((fig_dir / inflated_name).resolve())) >= 245:
                inflated_name = f"{direction}_inflated.png"
            if len(str((fig_dir / glass_name).resolve())) >= 245:
                glass_name = f"{direction}_glass.png"

        if args.use_cluster_pfwe:
            title = f"{direction.title()} modulations (voxel p<{args.voxel_p:.3g} unc, cluster FWE<0.05, T>{t_thr:.2f})"
        else:
            title = f"{direction.title()} modulations (voxel p<{args.voxel_p:.3g} unc, T>{t_thr:.2f})"
        vmax = overlays_vmax(direction_overlays, t_thr)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            make_combined_surface_views(direction_overlays, fig_dir / surface_name, title, t_thr, args.dpi, surf_kind="surface")
            make_combined_surface_views(direction_overlays, fig_dir / inflated_name, title, t_thr, args.dpi, surf_kind="inflated")
            if not args.fast_combine:
                make_combined_glass_brain(direction_overlays, fig_dir / glass_name, title, t_thr, args.dpi)
            make_combined_subcortical_axial(
                direction_overlays,
                fig_dir / f"{direction}_subcortical_axial.png",
                title,
                t_thr,
                args.dpi,
            )
        save_t_reference_colorbar(fig_dir / f"{direction}_t_reference.png", f"{direction.title()} T reference", t_thr, vmax, args.dpi)

    summary_df = pd.DataFrame(summary_rows)
    summary_path = out_dir / "combined_modulation_legend.csv"
    summary_df.to_csv(platform_path(summary_path), index=False, encoding="utf-8-sig")
    write_notes(out_dir, df, t_thr, True, args.two_sided, args.voxel_p, args.use_cluster_pfwe)

    print(f"Done. Wrote {summary_path}")
    print(f"Figures are in {fig_dir}")


def main() -> None:
    args = parse_args()
    if args.combine_modulations:
        run_combined_modulations(args)
    else:
        run_single_dir(args)


if __name__ == "__main__":
    main()
