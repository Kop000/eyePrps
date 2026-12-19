#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Collect final manuscript Figures 1--4 and generate Chinese Figures 2--3."""

from __future__ import annotations

import os
import shutil
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".matplotlib_cache"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
from sklearn.metrics import roc_curve

from make_unified_figure_subplots import (
    GROUP_COLORS,
    GROUP_FILLS,
    GROUP_ORDER,
    PACKAGE_DIR,
    load_prps_trajectories,
    load_repeat_roc_data,
    load_shap_importance,
)
from make_unified_figure2_subplots import figure3b_target_fdr
from plot_l2score_publication_corr_panels import build_panel_rows
from plot_style import (
    AXIS_LABEL_SIZE,
    BLUE,
    FIGURE_WIDTH_IN,
    INK,
    LEGEND_SIZE,
    LIGHT_BLUE,
    LIGHT_GRAY,
    NEUTRAL_GRAY,
    PANEL_LABEL_SIZE,
    PANEL_TITLE_SIZE,
    RED,
    ROC_REPEAT_COLORS,
    TICK_SIZE,
    apply_publication_style,
    save_publication_figure,
    style_plot_axis,
)


FINAL_MAIN_DIR = (
    PROJECT_ROOT
    / "correct_analysis"
    / "analysis"
    / "results"
    / "label_l2pro_relax"
    / "l2score_final_main"
)
DOC_DIR = PROJECT_ROOT.parent / "doc"
MODEL_REVISION_DIR = PACKAGE_DIR / "figures" / "publication_revision"
ANALYSIS_REVISION_DIR = FINAL_MAIN_DIR / "figure2" / "publication_revision"

CHINESE_FONT = ["Microsoft YaHei", "SimHei", "Arial"]

FEATURE_LABELS_ZH = {
    "Fixation count": "注视次数",
    "Fixation duration": "注视时长",
    "Regression-out count": "回视离开次数",
    "Skip count": "跳读次数",
}
PASSAGE_LABELS_ZH = {
    "Mars": "火星",
    "Supertanker": "超级油轮",
    "Math": "数学",
    "Global Positioning System": "全球定位系统",
    "Electric Circuit": "电路",
}
SENTENCE_LABELS_ZH = {
    "Sentence Complexity Index": "句子复杂度指数",
    "Mean Age of Acquisition": "平均习得年龄",
    "Flesch-Kincaid Grade": "Flesch–Kincaid 年级",
    "Flesch Reading Ease": "Flesch 阅读易读性",
    "Mean Syllables": "平均音节数",
    "Mean Word Length": "平均词长",
    "Content Word Ratio": "实词比例",
    "Mean Log Frequency (HAL)": "平均对数词频（HAL）",
    "Number of Words": "句子词数",
}
PARTICIPANT_LABELS_ZH = {
    "L2 Dominance": "L2 主导程度",
    "L2 Immersion": "L2 沉浸程度",
    "Receptive English vocabulary": "英语接受性词汇",
    "Reading comprehension": "阅读理解",
    "Orienting network efficiency": "定向网络效率",
    "Alerting network efficiency": "警觉网络效率",
    "Executive-control efficiency": "执行控制效率",
    "Planning efficiency": "计划效率",
    "Nonverbal abstract reasoning": "非言语抽象推理",
    "Verbal working memory": "语言工作记忆",
}


def apply_chinese_style() -> None:
    apply_publication_style()
    plt.rcParams.update(
        {
            "font.family": CHINESE_FONT,
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def add_heading(fig: plt.Figure, label: str, title: str, *, left: float, center: float, y: float) -> None:
    fig.text(left, y, label, fontsize=PANEL_LABEL_SIZE, fontweight="bold", ha="left", va="top")
    fig.text(center, y, title, fontsize=PANEL_TITLE_SIZE, fontweight="bold", ha="center", va="top")


def draw_roc_zh(ax, predictions, by_repeat, auc_row):
    mean_fpr = np.linspace(0.0, 1.0, 201)
    tpr_stack = []
    handles = []
    for index, (repeat, group) in enumerate(predictions.groupby("repeat", sort=True)):
        fpr, tpr, _ = roc_curve(
            group["true_label"].astype(int).to_numpy(),
            group["prob_class_1"].astype(float).to_numpy(),
        )
        interpolated = np.interp(mean_fpr, fpr, tpr)
        interpolated[0] = 0.0
        interpolated[-1] = 1.0
        tpr_stack.append(interpolated)
        line, = ax.step(
            fpr,
            tpr,
            where="post",
            color=ROC_REPEAT_COLORS[index],
            lw=0.9,
            alpha=0.85,
            zorder=2,
            label=f"重复 {int(repeat)}（AUC = {float(by_repeat.loc[repeat, 'auc']):.2f}）",
        )
        handles.append(line)
    stacked = np.vstack(tpr_stack)
    mean_tpr = stacked.mean(axis=0)
    repeat_sd = stacked.std(axis=0, ddof=1)
    band = ax.fill_between(
        mean_fpr,
        np.maximum(mean_tpr - repeat_sd, 0),
        np.minimum(mean_tpr + repeat_sd, 1),
        color=LIGHT_BLUE,
        alpha=0.42,
        lw=0,
        zorder=1,
        label="±1 SD",
    )
    chance, = ax.plot(
        [0, 1], [0, 1], ls="--", color=NEUTRAL_GRAY, lw=0.8, zorder=1, label="随机水平"
    )
    mean_line, = ax.plot(
        mean_fpr,
        mean_tpr,
        color=BLUE,
        lw=2.1,
        zorder=3,
        label=f"平均 ROC（AUC = {float(auc_row['mean']):.2f} ± {float(auc_row['sd']):.2f}）",
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ticks = np.linspace(0, 1, 6)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xlabel("假阳性率")
    ax.set_ylabel("真阳性率")
    style_plot_axis(ax, grid_axis="both")
    return [*handles, chance, mean_line, band]


def draw_shap_zh(ax, tracking) -> None:
    labels = [FEATURE_LABELS_ZH[label] for label in tracking["feature_label"]]
    ax.barh(
        labels[::-1],
        tracking["importance_mean"].to_numpy(dtype=float)[::-1],
        color=BLUE,
        edgecolor=INK,
        linewidth=0.35,
        height=0.66,
        zorder=2,
    )
    ax.set_xlim(0, 0.125)
    ax.set_xticks(np.arange(0, 0.121, 0.03))
    ax.set_xlabel("平均绝对 SHAP 值")
    ax.tick_params(axis="y", length=0, pad=3, labelsize=8.8)
    style_plot_axis(ax, grid_axis="x")


def draw_passage_zh(ax, summary, passage: str, *, show_y_ticks: bool) -> None:
    text_rows = summary.loc[summary["display_name"].eq(passage)]
    for group_name in GROUP_ORDER:
        group = text_rows.loc[text_rows["Group"].eq(group_name)].sort_values("sentence_id")
        x = group["sentence_id"].to_numpy(dtype=float)
        mean = group["mean_prp_score"].to_numpy(dtype=float)
        sem = group["sem_prp_score"].to_numpy(dtype=float)
        ax.fill_between(
            x,
            mean - sem,
            mean + sem,
            color=GROUP_FILLS[group_name],
            alpha=0.52,
            lw=0,
            zorder=1,
        )
        ax.plot(x, mean, color=GROUP_COLORS[group_name], lw=1.55, zorder=2)
    ax.set_title(PASSAGE_LABELS_ZH[passage], fontsize=10.0, fontweight="bold", pad=5)
    ax.set_xlim(0, 32)
    ax.set_ylim(0.25, 0.75)
    ax.set_xticks([0, 10, 20, 30])
    ax.set_yticks([0.3, 0.4, 0.5, 0.6, 0.7])
    if not show_y_ticks:
        ax.tick_params(labelleft=False)
    style_plot_axis(ax, grid_axis="y")


def make_figure2_zh() -> list[Path]:
    apply_chinese_style()
    predictions, by_repeat, auc_row = load_repeat_roc_data()
    tracking = load_shap_importance()
    trajectories = load_prps_trajectories()
    passages = list(PASSAGE_LABELS_ZH)

    fig = plt.figure(figsize=(FIGURE_WIDTH_IN, 8.10), facecolor="white")
    add_heading(fig, "A", "BiLSTM 模型 ROC 曲线", left=0.008, center=0.277, y=0.972)
    add_heading(fig, "B", "眼动特征 SHAP 重要性", left=0.508, center=0.756, y=0.972)
    add_heading(fig, "C", "句子级 PRPS 轨迹", left=0.008, center=0.500, y=0.565)

    roc_ax = fig.add_axes((0.085, 0.680, 0.345, 0.250))
    roc_handles = draw_roc_zh(roc_ax, predictions, by_repeat, auc_row)
    roc_ax.legend(
        handles=roc_handles,
        labels=[handle.get_label() for handle in roc_handles],
        loc="lower right",
        ncol=1,
        frameon=True,
        facecolor="white",
        edgecolor=LIGHT_GRAY,
        framealpha=0.96,
        handlelength=1.35,
        handletextpad=0.35,
        borderpad=0.28,
        labelspacing=0.12,
        prop={"family": "Microsoft YaHei", "size": 7.5},
    )

    draw_shap_zh(fig.add_axes((0.660, 0.680, 0.305, 0.250)), tracking)
    top_positions = (0.080, 0.382, 0.684)
    bottom_positions = (0.080, 0.540)
    for index, passage in enumerate(passages):
        bounds = (
            (top_positions[index], 0.350, 0.285, 0.140)
            if index < 3
            else (bottom_positions[index - 3], 0.150, 0.425, 0.140)
        )
        draw_passage_zh(fig.add_axes(bounds), trajectories, passage, show_y_ticks=index in (0, 3))

    fig.text(0.026, 0.320, "PRPS 分数", ha="center", va="center", rotation=90, fontsize=AXIS_LABEL_SIZE)
    fig.text(0.520, 0.083, "句子位置", ha="center", va="center", fontsize=AXIS_LABEL_SIZE)
    legend_lines = [
        Line2D([0], [0], color=BLUE, lw=1.7, label="低熟练度"),
        Line2D([0], [0], color=RED, lw=1.7, label="高熟练度"),
        (
            Patch(facecolor=GROUP_FILLS["Lower proficiency"], edgecolor="none", alpha=0.65),
            Patch(facecolor=GROUP_FILLS["Higher proficiency"], edgecolor="none", alpha=0.65),
        ),
    ]
    fig.legend(
        handles=legend_lines,
        labels=["低熟练度", "高熟练度", "阴影：± SEM"],
        handler_map={tuple: HandlerTuple(ndivide=None)},
        loc="lower center",
        bbox_to_anchor=(0.52, 0.025),
        bbox_transform=fig.transFigure,
        ncol=3,
        frameon=False,
        columnspacing=1.5,
        handlelength=2.0,
        fontsize=LEGEND_SIZE,
    )
    return save_publication_figure(fig, FINAL_MAIN_DIR, "Figure2_revised_zh")


def significance_marker(row) -> str:
    if np.isfinite(row.p_corrected) and row.p_corrected < 0.01:
        return "**"
    if np.isfinite(row.p_corrected) and row.p_corrected < 0.05:
        return "*"
    if np.isfinite(row.p_uncorrected) and row.p_uncorrected < 0.05:
        return "†"
    return ""


def draw_correlation_zh(ax, rows, *, sentence: bool) -> None:
    expected = 9 if sentence else 10
    if len(rows) != expected:
        raise ValueError(f"Expected {expected} correlation rows; found {len(rows)}")
    if sentence:
        positions = np.linspace(1.2, 11.0, 9)
        groups = [("句子特征", 0.0)]
        label_map = SENTENCE_LABELS_ZH
    else:
        positions = np.r_[1.2, 2.25, np.linspace(4.0, 11.0, 8)]
        groups = [("语言经历", 0.0), ("认知指标", 3.13)]
        label_map = PARTICIPANT_LABELS_ZH
    ax.set_xlim(-0.6, 0.6)
    ax.set_xticks((-0.6, -0.3, 0.0, 0.3, 0.6))
    ax.set_ylim(11.7, -0.65)
    ax.set_yticks([])
    ax.set_xlabel("Pearson 相关系数 r", fontsize=AXIS_LABEL_SIZE, labelpad=6)
    style_plot_axis(ax, grid_axis="x")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.axvline(0, color=NEUTRAL_GRAY, linewidth=0.9, zorder=1)
    transform = ax.get_yaxis_transform()
    for group, y in groups:
        ax.text(
            -1.53,
            y,
            group,
            transform=transform,
            ha="left",
            va="center",
            fontsize=9.2,
            fontweight="bold",
            color=INK,
            clip_on=False,
        )
    for row, y in zip(rows, positions):
        ax.text(
            -0.08,
            y,
            label_map[row.label],
            transform=transform,
            ha="right",
            va="center",
            fontsize=TICK_SIZE,
            color=INK,
            clip_on=False,
        )
        ax.scatter(
            row.r,
            y,
            s=64,
            facecolor=RED if row.r > 0 else BLUE,
            edgecolor=INK,
            linewidth=0.45,
            zorder=3,
        )
        ax.text(
            1.07,
            y,
            f"{row.r:.2f}{significance_marker(row)}",
            transform=transform,
            ha="left",
            va="center",
            fontsize=TICK_SIZE,
            color=INK,
            clip_on=False,
        )


def make_figure3_zh() -> list[Path]:
    apply_chinese_style()
    sentence_rows, participant_rows = build_panel_rows(
        FINAL_MAIN_DIR / "sentence",
        FINAL_MAIN_DIR / "behavior",
        cognitive_behavior_dir=FINAL_MAIN_DIR / "ppvt_raw_revision" / "behavior",
    )
    sentence_rows = [row for row in sentence_rows if row.group != "Eye-movement measures"]
    participant_rows = [row for row in participant_rows if row.label != "L2 Proficiency"]
    participant_rows = figure3b_target_fdr(participant_rows)
    sentence_rows = sorted(sentence_rows, key=lambda row: abs(row.r), reverse=True)
    participant_rows = [
        row
        for group in ("Language history", "Cognitive measures")
        for row in sorted(
            (row for row in participant_rows if row.group == group),
            key=lambda row: abs(row.r),
            reverse=True,
        )
    ]
    fig = plt.figure(figsize=(FIGURE_WIDTH_IN, 5.05), facecolor="white")
    add_heading(fig, "A", "句子级 PRPS 关联", left=0.008, center=0.27, y=0.965)
    add_heading(fig, "B", "参与者级预测关联", left=0.508, center=0.75, y=0.965)
    draw_correlation_zh(fig.add_axes([0.275, 0.15, 0.153, 0.735]), sentence_rows, sentence=True)
    draw_correlation_zh(fig.add_axes([0.755, 0.15, 0.153, 0.735]), participant_rows, sentence=False)
    return save_publication_figure(fig, FINAL_MAIN_DIR, "Figure3_correlations_zh")


def copy_checked(source: Path, destination: Path) -> Path:
    if not source.exists():
        raise FileNotFoundError(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    return destination


def collect_existing_figures() -> list[Path]:
    outputs = []
    figure1_sources = {
        "Figure1_schematic.pptx": DOC_DIR / "Figure1_new_schematic_real_outputs_compact_high_prps_final.pptx",
        "Figure1_schematic_zh.pptx": DOC_DIR / "Figure1_new_schematic_real_outputs_compact_high_prps_final_汉化.pptx",
        "Figure1_schematic_zh.png": DOC_DIR / "Figure1_new_schematic_real_outputs_compact_high_prps_final_汉化_01(1).png",
    }
    for destination_name, source in figure1_sources.items():
        outputs.append(copy_checked(source, FINAL_MAIN_DIR / destination_name))

    for suffix in ("pdf", "svg", "png"):
        outputs.append(
            copy_checked(
                MODEL_REVISION_DIR / f"Figure2_revised.{suffix}",
                FINAL_MAIN_DIR / f"Figure2_revised.{suffix}",
            )
        )
        outputs.append(
            copy_checked(
                ANALYSIS_REVISION_DIR / f"Figure3_correlations.{suffix}",
                FINAL_MAIN_DIR / f"Figure3_correlations.{suffix}",
            )
        )
        outputs.append(
            copy_checked(
                ANALYSIS_REVISION_DIR / f"Figure4_fMRI_ROI.{suffix}",
                FINAL_MAIN_DIR / f"Figure4_fMRI_ROI.{suffix}",
            )
        )
    outputs.append(
        copy_checked(
            ANALYSIS_REVISION_DIR / "Figure3B_PRPS_target_FDR.csv",
            FINAL_MAIN_DIR / "Figure3B_PRPS_target_FDR.csv",
        )
    )
    return outputs


def main() -> None:
    outputs = collect_existing_figures()
    outputs.extend(make_figure2_zh())
    outputs.extend(make_figure3_zh())
    print(f"Collected/generated {len(outputs)} files in {FINAL_MAIN_DIR}")
    for path in outputs:
        print(path)


if __name__ == "__main__":
    main()
