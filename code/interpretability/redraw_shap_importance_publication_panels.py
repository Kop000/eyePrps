from __future__ import annotations

import argparse
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[4]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".matplotlib_cache"))

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image
from matplotlib import font_manager


DEFAULT_SHAP_DIR = (
    PROJECT_ROOT
    / "correct_analysis"
    / "results"
    / "l2_pro_relax"
    / "clear"
    / "509_textstimus_textcon_sen"
    / "experiment_20260518_164720"
    / "shap"
    / "run_20260518_171053_runall_runs"
)

EYE_DISPLAY_NAMES = {
    "TRIAL_FIXATION_COUNT": "Fixation Count",
    "TRIAL_DWELL_TIME": "Fixation Duration",
    "Skip_Count": "Skip Count",
    "Count_Regress_Out": "Regression-Out Count",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Redraw SHAP eye-feature and text-importance panels for publication."
    )
    parser.add_argument("--shap-dir", type=Path, default=DEFAULT_SHAP_DIR)
    parser.add_argument("--show-values", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def apply_publication_style() -> None:
    available_fonts = {font.name for font in font_manager.fontManager.ttflist}
    font_family = next(
        (name for name in ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"] if name in available_fonts),
        "DejaVu Sans",
    )
    plt.rcParams.update(
        {
            "font.family": font_family,
            "font.size": 8.5,
            "axes.titlesize": 10,
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def load_eye_importance(shap_dir: Path) -> pd.DataFrame:
    path = shap_dir / "shap_feature_importance_aggregated.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_csv(path)
    required = {"feature", "mean_abs_shap"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in {path}: {sorted(missing)}")
    df = df[df["feature"].isin(EYE_DISPLAY_NAMES)].copy()
    df["mean_abs_shap"] = pd.to_numeric(df["mean_abs_shap"], errors="coerce")
    df = df.dropna(subset=["mean_abs_shap"])
    if "importance_rank_abs" in df.columns:
        df["importance_rank_abs"] = pd.to_numeric(df["importance_rank_abs"], errors="coerce")
        df = df.sort_values(["importance_rank_abs", "mean_abs_shap"], ascending=[True, False])
    else:
        df = df.sort_values("mean_abs_shap", ascending=False)
    df["label"] = df["feature"].map(EYE_DISPLAY_NAMES)
    return df[["label", "mean_abs_shap"]].reset_index(drop=True)


def load_text_importance(shap_dir: Path) -> pd.DataFrame:
    path = shap_dir / "shap_text_importance.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_csv(path)
    required = {"text_id", "mean_abs_shap"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in {path}: {sorted(missing)}")
    df["mean_abs_shap"] = pd.to_numeric(df["mean_abs_shap"], errors="coerce")
    df["text_id"] = pd.to_numeric(df["text_id"], errors="coerce")
    df = df.dropna(subset=["text_id", "mean_abs_shap"]).copy()
    if "importance_rank_abs" in df.columns:
        df["importance_rank_abs"] = pd.to_numeric(df["importance_rank_abs"], errors="coerce")
        df = df.sort_values(["importance_rank_abs", "mean_abs_shap"], ascending=[True, False])
    else:
        df = df.sort_values("mean_abs_shap", ascending=False)
    df["label"] = df["text_id"].astype(int).map(lambda value: f"Text {value}")
    return df[["label", "mean_abs_shap"]].reset_index(drop=True)


def plot_shap_bar_panel(
    ax: plt.Axes,
    labels: list[str],
    values: list[float],
    title: str,
    *,
    show_values: bool = True,
) -> None:
    bar_height = 0.68
    bar_color = "#4C78A8"
    bars = ax.barh(
        labels,
        values,
        height=bar_height,
        color=bar_color,
        edgecolor="none",
        alpha=1.0,
    )
    ax.invert_yaxis()
    ax.set_title(title, loc="left", fontsize=10, fontweight="bold", pad=6)
    ax.set_xlabel("Mean absolute SHAP value", fontsize=9.5, labelpad=5)
    ax.tick_params(axis="x", labelsize=8, length=3, width=0.8)
    ax.tick_params(axis="y", labelsize=8.5, length=0, pad=8)
    for label in ax.get_yticklabels():
        label.set_horizontalalignment("right")

    panel_max = max(values) if values else 0.0
    offset = panel_max * 0.012 if panel_max > 0 else 0.001
    ax.set_xlim(0, panel_max * 1.14 if panel_max > 0 else 1.0)

    if show_values:
        for bar, value in zip(bars, values):
            ax.text(
                value + offset,
                bar.get_y() + bar.get_height() / 2,
                f"{value:.3f}",
                va="center",
                ha="left",
                fontsize=8,
            )

    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#D9E0E8", linewidth=0.7, alpha=0.8)
    ax.grid(axis="y", visible=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.set_facecolor("white")


def image_report(path: Path) -> str:
    with Image.open(path) as img:
        dpi = img.info.get("dpi", (600, 600))
        dpi_x = dpi[0] if isinstance(dpi, tuple) else float(dpi)
        width_cm = img.size[0] / dpi_x * 2.54
        return f"{path.name}: pixels={img.size}, dpi={dpi}, width_cm={width_cm:.2f}"


def main() -> None:
    args = parse_args()
    shap_dir = args.shap_dir.resolve()
    out_dir = shap_dir / "publication"
    out_dir.mkdir(parents=True, exist_ok=True)

    eye = load_eye_importance(shap_dir)
    text = load_text_importance(shap_dir)

    apply_publication_style()
    width_inch = 18 / 2.54
    height_inch = 14 / 2.54
    fig = plt.figure(figsize=(width_inch, height_inch), constrained_layout=False, facecolor="white")
    gs = fig.add_gridspec(
        2,
        1,
        height_ratios=[4, 5],
        hspace=0.38,
        left=0.25,
        right=0.97,
        top=0.94,
        bottom=0.11,
    )
    ax_a = fig.add_subplot(gs[0])
    ax_b = fig.add_subplot(gs[1])

    plot_shap_bar_panel(
        ax_a,
        eye["label"].tolist(),
        eye["mean_abs_shap"].tolist(),
        "Eye-movement feature importance",
        show_values=args.show_values,
    )
    plot_shap_bar_panel(
        ax_b,
        text["label"].tolist(),
        text["mean_abs_shap"].tolist(),
        "Text-specific importance",
        show_values=args.show_values,
    )

    fig.text(0.015, 0.94, "A", fontsize=13, fontweight="bold", ha="left", va="top")
    fig.text(0.015, 0.49, "B", fontsize=13, fontweight="bold", ha="left", va="top")

    out_base = out_dir / "Figure_1_SHAP_combined_vertical"
    output_pdf = out_base.with_suffix(".pdf")
    output_png = out_base.with_suffix(".png")
    output_tiff = out_base.with_suffix(".tiff")

    fig.savefig(output_pdf, format="pdf", facecolor="white")
    fig.savefig(output_png, format="png", dpi=600, facecolor="white")
    fig.savefig(
        output_tiff,
        format="tiff",
        dpi=600,
        facecolor="white",
        pil_kwargs={"compression": "tiff_lzw"},
    )
    plt.close(fig)

    print(f"Saved PDF: {output_pdf}")
    print(f"Saved PNG: {output_png}")
    print(f"Saved TIFF: {output_tiff}")
    print(image_report(output_png))
    print(image_report(output_tiff))


if __name__ == "__main__":
    main()
