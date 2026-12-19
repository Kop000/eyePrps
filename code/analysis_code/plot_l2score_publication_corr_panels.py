from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.patches import Rectangle
from matplotlib.transforms import blended_transform_factory


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_L2SCORE_DIR = (
    PROJECT_ROOT
    / "correct_analysis"
    / "analysis"
    / "results"
    / "label_l2pro_relax"
    / "l2score"
)
DEFAULT_SENTENCE_DIR = DEFAULT_L2SCORE_DIR / "sentence"
DEFAULT_BEHAVIOR_DIR = DEFAULT_L2SCORE_DIR / "behavior"

SENTENCE_EYE_ORDER = [
    "Sentence Fixation Duration",
    "Sentence Fixation Count",
    "Sentence Skip Count",
    "Sentence Regression-Out Count",
]
SENTENCE_COMPLEXITY_ORDER = [
    "Sentence Complexity Index",
    "Flesch Reading Ease",
    "Flesch-Kincaid Grade",
    "Number of Words",
    "Mean Word Length",
    "Mean Syllables",
    "Mean Age of Acquisition",
    "Mean Log Frequency (HAL)",
    "Content Word Ratio",
]
LANGUAGE_HISTORY_ORDER = [
    "L2 Proficiency",
    "L2 Immersion",
    "L2 Dominance",
]
COGNITIVE_ORDER = [
    "Alerting network efficiency",
    "Orienting network efficiency",
    "Executive-control efficiency",
    "Verbal working memory",
    "Reading comprehension",
    "Receptive English vocabulary",
    "Nonverbal abstract reasoning",
    "Planning efficiency",
]


@dataclass(frozen=True)
class MatrixSet:
    corr: pd.DataFrame
    p_uncorrected: pd.DataFrame
    p_corrected: pd.DataFrame


@dataclass(frozen=True)
class RowSpec:
    group: str
    label: str
    r: float
    p_uncorrected: float
    p_corrected: float


def read_matrix(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path, index_col=0)


def load_matrix_set(corr_path: Path, p_uncorrected_path: Path, p_corrected_path: Path) -> MatrixSet:
    return MatrixSet(
        corr=read_matrix(corr_path),
        p_uncorrected=read_matrix(p_uncorrected_path),
        p_corrected=read_matrix(p_corrected_path),
    )


def first_existing(candidates: list[Path]) -> Path:
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def pick_pair(matrix: pd.DataFrame, target: str, variable: str) -> float:
    if target in matrix.index and variable in matrix.columns:
        return float(matrix.loc[target, variable])
    if variable in matrix.index and target in matrix.columns:
        return float(matrix.loc[variable, target])
    raise KeyError(f"Missing pair in matrix: {target!r} vs {variable!r}")


def pick_target(matrix: pd.DataFrame, candidates: list[str]) -> str:
    labels = set(map(str, matrix.index)) | set(map(str, matrix.columns))
    for candidate in candidates:
        if candidate in labels:
            return candidate
    return candidates[0]


def extract_rows(
    matrix_set: MatrixSet,
    *,
    target: str,
    group: str,
    variables: list[str],
) -> list[RowSpec]:
    rows: list[RowSpec] = []
    for variable in variables:
        rows.append(
            RowSpec(
                group=group,
                label=variable,
                r=pick_pair(matrix_set.corr, target, variable),
                p_uncorrected=pick_pair(matrix_set.p_uncorrected, target, variable),
                p_corrected=pick_pair(matrix_set.p_corrected, target, variable),
            )
        )
    return rows


def apply_publication_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8,
            "axes.titlesize": 9,
            "axes.labelsize": 8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 600,
        }
    )


def value_text_color(r_value: float) -> str:
    if not np.isfinite(r_value):
        return "black"
    return "white" if abs(r_value) >= 0.58 else "black"


def draw_status_dot(ax: plt.Axes, x: float, y: float, significant: bool) -> None:
    if significant:
        ax.scatter([x], [y], s=26, marker="o", facecolors="black", edgecolors="black", linewidths=0.7)
    else:
        ax.scatter([x], [y], s=26, marker="o", facecolors="white", edgecolors="#b8b8b8", linewidths=0.9)


def draw_status_dot_blended(
    ax: plt.Axes,
    transform,
    x: float,
    y: float,
    significant: bool,
) -> None:
    if significant:
        ax.plot(
            [x],
            [y],
            marker="o",
            markersize=4.7,
            markerfacecolor="black",
            markeredgecolor="black",
            linestyle="None",
            transform=transform,
            clip_on=False,
        )
    else:
        ax.plot(
            [x],
            [y],
            marker="o",
            markersize=4.7,
            markerfacecolor="white",
            markeredgecolor="#b8b8b8",
            markeredgewidth=0.9,
            linestyle="None",
            transform=transform,
            clip_on=False,
        )


def draw_panel(
    ax: plt.Axes,
    rows: list[RowSpec],
    *,
    title: str,
    heatmap_header: str,
    cmap,
    norm: Normalize,
) -> None:
    row_height = 1.0
    gap_height = 0.55
    header_height = 0.92
    y_positions: list[float] = []
    group_y: dict[str, float] = {}
    cursor = header_height
    last_group = None

    for row in rows:
        if row.group != last_group:
            if last_group is not None:
                cursor += gap_height
            group_y[row.group] = cursor
            cursor += 0.62
            last_group = row.group
        y_positions.append(cursor)
        cursor += row_height

    max_y = cursor - 0.2
    heat_x = 3.25
    unc_x = 4.55
    corr_x = 5.65
    ax.set_xlim(0, 6.2)
    ax.set_ylim(max_y, 0)
    ax.axis("off")

    ax.text(0.0, 0.05, title, ha="left", va="bottom", fontsize=9, fontweight="bold")
    ax.text(heat_x, 0.76, heatmap_header, ha="center", va="center", fontsize=7.5)
    ax.text(unc_x, 0.76, "Uncorrected", ha="center", va="center", fontsize=7.5)
    ax.text(corr_x, 0.76, "FDR-corrected", ha="center", va="center", fontsize=7.5)

    for group, y in group_y.items():
        ax.text(0.0, y, group, ha="left", va="center", fontsize=8, fontweight="bold")

    for row, y in zip(rows, y_positions):
        ax.text(0.0, y + 0.5, row.label, ha="left", va="center", fontsize=7.2)
        color = cmap(norm(row.r)) if np.isfinite(row.r) else "#f2f2f2"
        ax.add_patch(Rectangle((heat_x - 0.38, y + 0.12), 0.76, 0.76, facecolor=color, edgecolor="white", linewidth=0.7))
        r_label = "NA" if not np.isfinite(row.r) else f"{row.r:.2f}"
        ax.text(
            heat_x,
            y + 0.5,
            r_label,
            ha="center",
            va="center",
            fontsize=7.5,
            color=value_text_color(row.r),
        )
        draw_status_dot(ax, unc_x, y + 0.5, np.isfinite(row.p_uncorrected) and row.p_uncorrected < 0.05)
        draw_status_dot(ax, corr_x, y + 0.5, np.isfinite(row.p_corrected) and row.p_corrected < 0.05)


def build_panel_rows(
    sentence_dir: Path,
    behavior_dir: Path,
    *,
    cognitive_behavior_dir: Path | None = None,
) -> tuple[list[RowSpec], list[RowSpec]]:
    cognitive_dir = cognitive_behavior_dir or behavior_dir
    eye = load_matrix_set(
        sentence_dir / "l2score_eye_raw_pearson_corr_matrix.csv",
        sentence_dir / "l2score_eye_raw_pearson_p_uncorrected_matrix.csv",
        sentence_dir / "l2score_eye_raw_pearson_p_fdr_matrix.csv",
    )
    complexity = load_matrix_set(
        sentence_dir / "sentence_complexity_pearson_corr.csv",
        sentence_dir / "sentence_complexity_pearson_p_uncorrected.csv",
        sentence_dir / "sentence_complexity_pearson_p_fdr.csv",
    )
    language_history = load_matrix_set(
        behavior_dir / "subject_l2score_l2_indices_pearson_corr.csv",
        behavior_dir / "subject_l2score_l2_indices_pearson_p_uncorrected.csv",
        behavior_dir / "subject_l2score_l2_indices_pearson_p_fdr.csv",
    )
    cognitive = load_matrix_set(
        first_existing(
            [
                cognitive_dir / "publication" / "l2_behav_pearson_corr_raven_raw_publication.csv",
                cognitive_dir / "l2_behav_pearson_corr.csv",
            ]
        ),
        first_existing(
            [
                cognitive_dir / "publication" / "l2_behav_pearson_p_uncorrected_raven_raw_publication.csv",
                cognitive_dir / "l2_behav_pearson_p_uncorrected.csv",
            ]
        ),
        first_existing(
            [
                cognitive_dir / "publication" / "l2_behav_pearson_p_fdr_raven_raw_publication.csv",
                cognitive_dir / "l2_behav_pearson_p_fdr.csv",
            ]
        ),
    )

    eye_target = pick_target(eye.corr, ["PRP score", "L2 Score"])
    complexity_target = pick_target(complexity.corr, ["PRP score", "L2 Score Probability", "L2 Score"])
    language_target = pick_target(language_history.corr, ["PRP score", "L2 Score"])
    cognitive_target = pick_target(cognitive.corr, ["PRP score", "L2 Score"])

    panel_a = [
        *extract_rows(eye, target=eye_target, group="Eye-movement measures", variables=SENTENCE_EYE_ORDER),
        *extract_rows(
            complexity,
            target=complexity_target,
            group="Sentence characteristics",
            variables=SENTENCE_COMPLEXITY_ORDER,
        ),
    ]
    panel_b = [
        *extract_rows(
            language_history,
            target=language_target,
            group="Language history",
            variables=LANGUAGE_HISTORY_ORDER,
        ),
        *extract_rows(cognitive, target=cognitive_target, group="Cognitive measures", variables=COGNITIVE_ORDER),
    ]
    return panel_a, panel_b


def save_outputs(fig: plt.Figure, out_bases: list[Path]) -> None:
    for out_base in out_bases:
        out_base.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_base.with_suffix(".png"), bbox_inches="tight", dpi=600)
        fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight")


def fdr_stars(p_value: float) -> str:
    if not np.isfinite(p_value):
        return ""
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    return ""


def panel_norm(rows: list[RowSpec]) -> Normalize:
    finite_abs = [abs(row.r) for row in rows if np.isfinite(row.r)]
    if not finite_abs:
        return Normalize(vmin=-1.0, vmax=1.0)
    vmax = min(1.0, max(0.1, float(np.ceil(max(finite_abs) * 10) / 10)))
    return Normalize(vmin=-vmax, vmax=vmax)


def draw_coefficient_panel(
    ax: plt.Axes,
    rows: list[RowSpec],
    *,
    title: str,
    cmap,
    norm: Normalize,
) -> None:
    row_gap = 1.0
    group_gap = 0.7
    y_positions: list[float] = []
    group_y: dict[str, float] = {}
    cursor = 0.0
    last_group = None

    for row in rows:
        if row.group != last_group:
            if last_group is not None:
                cursor += group_gap
            group_y[row.group] = cursor
            cursor += 0.72
            last_group = row.group
        y_positions.append(cursor)
        cursor += row_gap

    ax.set_xlim(-1.0, 1.0)
    ax.set_ylim(cursor - 0.25, -0.6)
    ax.set_title(title, loc="left", fontweight="bold", pad=8)
    ax.axvline(0, color="#6f6f6f", linewidth=0.8)
    ax.grid(axis="x", color="#dedede", linewidth=0.7)
    ax.set_xlabel("Pearson's r")
    ax.set_yticks([])
    ax.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)

    label_transform = blended_transform_factory(ax.transAxes, ax.transData)
    for group, y in group_y.items():
        ax.text(-0.43, y, group, transform=label_transform, ha="left", va="center", fontweight="bold", clip_on=False)

    ax.text(1.02, -0.08, "r", transform=ax.transAxes, ha="left", va="bottom", fontsize=7.5)
    ax.text(1.22, -0.08, "Uncorrected", transform=ax.transAxes, ha="center", va="bottom", fontsize=7.0)
    ax.text(1.50, -0.08, "FDR", transform=ax.transAxes, ha="center", va="bottom", fontsize=7.5)

    for row, y in zip(rows, y_positions):
        ax.text(-0.43, y, row.label, transform=label_transform, ha="left", va="center", fontsize=7.2, clip_on=False)
        ax.scatter(
            [row.r],
            [y],
            s=42,
            marker="o",
            facecolors=[cmap(norm(row.r))],
            edgecolors="black",
            linewidths=0.45,
            zorder=3,
        )
        ax.text(
            1.02,
            y,
            f"{row.r:.2f}{fdr_stars(row.p_corrected)}",
            transform=label_transform,
            ha="left",
            va="center",
            fontsize=7.2,
            clip_on=False,
        )
        draw_status_dot_blended(
            ax,
            label_transform,
            1.22,
            y,
            np.isfinite(row.p_uncorrected) and row.p_uncorrected < 0.05,
        )
        draw_status_dot_blended(
            ax,
            label_transform,
            1.50,
            y,
            np.isfinite(row.p_corrected) and row.p_corrected < 0.05,
        )


def save_coefficient_figure(
    panel_a: list[RowSpec],
    panel_b: list[RowSpec],
    *,
    sentence_dir: Path,
    behavior_dir: Path,
    cmap,
    norm: Normalize,
) -> None:
    fig, axes = plt.subplots(
        nrows=2,
        ncols=1,
        figsize=(6.8, 8.4),
        gridspec_kw={"height_ratios": [len(panel_a) + 2.6, len(panel_b) + 2.6], "hspace": 0.34},
    )
    draw_coefficient_panel(
        axes[0],
        panel_a,
        title="A  Sentence-level correlations with PRP score",
        cmap=cmap,
        norm=norm,
    )
    draw_coefficient_panel(
        axes[1],
        panel_b,
        title="B  Participant-level correlations with PRP score",
        cmap=cmap,
        norm=norm,
    )
    fig.text(
        0.42,
        0.018,
        "Sentence eye-movement p values use participant/item two-way clustered inference; all FDR markers use the displayed test family.",
        ha="left",
        va="bottom",
        fontsize=7,
    )
    fig.subplots_adjust(left=0.42, right=0.76, bottom=0.075, top=0.96)
    save_outputs(
        fig,
        [
            sentence_dir / "publication" / "l2score_correlation_coefficient_publication",
            behavior_dir / "publication" / "l2score_correlation_coefficient_publication",
        ],
    )
    plt.close(fig)


def save_single_coefficient_figure(
    rows: list[RowSpec],
    *,
    title: str,
    out_bases: list[Path],
    cmap,
    norm: Normalize,
) -> None:
    fig_height = max(4.2, 2.1 + 0.33 * len(rows))
    fig, ax = plt.subplots(figsize=(6.8, fig_height))
    draw_coefficient_panel(ax, rows, title=title, cmap=cmap, norm=norm)
    fig.subplots_adjust(left=0.42, right=0.76, bottom=0.24, top=0.92)

    cax = fig.add_axes([0.42, 0.105, 0.34, 0.028])
    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cbar.ax.set_title("Pearson r", fontsize=7.2, pad=3)
    cbar.ax.tick_params(labelsize=7)
    cbar.set_ticks([norm.vmin, 0.0, norm.vmax])

    fig.text(
        0.42,
        0.028,
        "Filled circles indicate p < .05 before FDR; * FDR < .05; ** FDR < .01; *** FDR < .001. "
        "Sentence eye-movement p values use participant/item two-way clustered inference.",
        ha="left",
        va="bottom",
        fontsize=7,
    )
    save_outputs(fig, out_bases)
    plt.close(fig)


def save_split_coefficient_figures(
    panel_a: list[RowSpec],
    panel_b: list[RowSpec],
    *,
    out_dir: Path,
    cmap,
) -> None:
    save_single_coefficient_figure(
        panel_a,
        title="A  Sentence-level correlations with PRP score",
        out_bases=[out_dir / "prp_score_correlation_coefficient_sentence_publication"],
        cmap=cmap,
        norm=panel_norm(panel_a),
    )
    save_single_coefficient_figure(
        panel_b,
        title="B  Participant-level correlations with PRP score",
        out_bases=[out_dir / "prp_score_correlation_coefficient_participant_publication"],
        cmap=cmap,
        norm=panel_norm(panel_b),
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build two-panel publication figure for PRP-score correlations from existing matrix CSV outputs."
    )
    parser.add_argument("--sentence-dir", type=Path, default=DEFAULT_SENTENCE_DIR)
    parser.add_argument("--behavior-dir", type=Path, default=DEFAULT_BEHAVIOR_DIR)
    parser.add_argument("--out-name", default="l2score_correlation_two_panel_publication")
    parser.add_argument(
        "--split-coefficient-out-dir",
        type=Path,
        default=None,
        help="Optional directory for separate sentence/participant coefficient figures, each with its own colorbar.",
    )
    args = parser.parse_args()

    apply_publication_style()
    panel_a, panel_b = build_panel_rows(args.sentence_dir, args.behavior_dir)

    cmap = LinearSegmentedColormap.from_list("soft_rdbu", ["#5f87bd", "#f4f1ef", "#b86666"])
    norm = Normalize(vmin=-1, vmax=1)
    fig, axes = plt.subplots(
        nrows=2,
        ncols=1,
        figsize=(6.15, 8.2),
        gridspec_kw={"height_ratios": [len(panel_a) + 2.8, len(panel_b) + 2.8], "hspace": 0.16},
    )
    draw_panel(
        axes[0],
        panel_a,
        title="A  Sentence-level correlations with PRP score",
        heatmap_header="PRP score",
        cmap=cmap,
        norm=norm,
    )
    draw_panel(
        axes[1],
        panel_b,
        title="B  Participant-level correlations with PRP score",
        heatmap_header="PRP score",
        cmap=cmap,
        norm=norm,
    )

    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes, orientation="vertical", fraction=0.035, pad=0.02)
    cbar.set_label("Pearson's r")
    cbar.set_ticks([-1.0, -0.5, 0.0, 0.5, 1.0])

    fig.text(
        0.02,
        0.012,
        "Filled circles indicate statistical significance at p < .05. "
        "Uncorrected is before FDR and Corrected is FDR-adjusted. Sentence eye-movement p values "
        "use participant/item two-way clustered inference.",
        ha="left",
        va="bottom",
        fontsize=7,
    )

    save_outputs(
        fig,
        [
            args.sentence_dir / "publication" / args.out_name,
            args.behavior_dir / "publication" / args.out_name,
        ],
    )
    plt.close(fig)
    save_coefficient_figure(
        panel_a,
        panel_b,
        sentence_dir=args.sentence_dir,
        behavior_dir=args.behavior_dir,
        cmap=cmap,
        norm=norm,
    )
    if args.split_coefficient_out_dir is not None:
        save_split_coefficient_figures(panel_a, panel_b, out_dir=args.split_coefficient_out_dir, cmap=cmap)


if __name__ == "__main__":
    main()
