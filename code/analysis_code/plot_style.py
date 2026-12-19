"""Shared publication style for Figures 2–4 (188 mm two-column width).

The signed-T map uses a diverging palette with a neutral zero; its statistical
limits are supplied by the existing surface-projection code, not by this file.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap


BLUE = "#397FB1"
RED = "#C8756B"
LIGHT_BLUE = "#BFD8E9"
LIGHT_RED = "#F1D3CE"
INK = "#253244"
LIGHT_GRAY = "#DCE2E7"
WHITE = "#FFFFFF"
NEUTRAL_GRAY = "#8795A1"
ROC_REPEAT_COLORS = ("#A9BDCC", "#829FB3", "#B7C6D0", "#6F91A9", "#94ABB9")

FIGURE_WIDTH_MM = 188.0
FIGURE_WIDTH_IN = FIGURE_WIDTH_MM / 25.4
PANEL_LABEL_SIZE = 11.5
PANEL_TITLE_SIZE = 11.0
PASSAGE_TITLE_SIZE = 10.0
AXIS_LABEL_SIZE = 9.5
TICK_SIZE = 8.5
LEGEND_SIZE = 8.2
AXIS_LINEWIDTH = 0.8


def apply_publication_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": TICK_SIZE,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "figure.facecolor": WHITE,
            "axes.facecolor": WHITE,
            "savefig.facecolor": WHITE,
            "axes.titlesize": PANEL_TITLE_SIZE,
            "axes.titleweight": "bold",
            "axes.labelsize": AXIS_LABEL_SIZE,
            "xtick.labelsize": TICK_SIZE,
            "ytick.labelsize": TICK_SIZE,
            "legend.fontsize": LEGEND_SIZE,
            "axes.linewidth": AXIS_LINEWIDTH,
            "xtick.major.width": AXIS_LINEWIDTH,
            "ytick.major.width": AXIS_LINEWIDTH,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.dpi": 600,
        }
    )


def style_plot_axis(ax: plt.Axes, *, grid_axis: str | None = None) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for spine in ax.spines.values():
        spine.set_linewidth(AXIS_LINEWIDTH)
    ax.tick_params(direction="out", length=3.0, width=AXIS_LINEWIDTH)
    if grid_axis:
        ax.grid(axis=grid_axis, color=LIGHT_GRAY, linewidth=0.55)
        ax.set_axisbelow(True)


def add_panel_heading(
    fig: plt.Figure,
    label: str,
    title: str,
    *,
    left: float,
    center: float,
    y: float,
) -> None:
    fig.text(left, y, label, fontsize=PANEL_LABEL_SIZE, fontweight="bold",
             ha="left", va="top")
    fig.text(center, y, title, fontsize=PANEL_TITLE_SIZE, fontweight="bold",
             ha="center", va="top")


def signed_t_colormap() -> LinearSegmentedColormap:
    """Graduated blue/neutral/red signed-T map with a narrow neutral region.

    The plotting code supplies the existing symmetric T limits; these stops
    give projected low-to-mid T values distinguishable shades without changing
    the threshold, statistical values, or colorbar limits.
    """
    return LinearSegmentedColormap.from_list(
        "publication_signed_t",
        [
            (0.000, "#194A83"),
            (0.209, "#2F70AA"),
            (0.325, "#5A9BC5"),
            (0.424, "#A7CBDD"),
            (0.477, "#DBE7EB"),
            (0.500, "#E5E5E5"),
            (0.523, "#F3DED8"),
            (0.576, "#EFB6A7"),
            (0.675, "#DC725F"),
            (0.791, "#C24A48"),
            (1.000, "#8F2735"),
        ],
    )


def save_publication_figure(fig: plt.Figure, output_dir: Path, stem: str) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = [output_dir / f"{stem}.{suffix}" for suffix in ("pdf", "svg", "png")]
    for path in paths:
        kwargs = {"dpi": 600} if path.suffix == ".png" else {}
        fig.savefig(path, facecolor=WHITE, edgecolor="none", **kwargs)
    plt.close(fig)
    return paths
