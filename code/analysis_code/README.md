# Figure generation code (Figures 1–4)

This folder contains the scripts used for the manuscript Figures 1–4 and their
input statistics. Intermediate exploratory scripts are not included.

## Figure 1 — study workflow and model framework

- `export_figure1_assets.py` — programmatic SVG drawing of the study workflow
  and BiLSTM analysis framework.
- `fully_localize_figure1.py` — localizes labels in the final Figure 1
  PowerPoint/PNG asset.
- `collect_manuscript_figures_and_translate.py` — collects Figure 1 assets and
  generates Chinese Figure 2/3 versions plus the collected figure set.

## Figure 2 — ROC, SHAP, and sentence-level PRPS trajectories

- `make_unified_figure_subplots.py` — generates the three-panel Figure 2
  (ROC curves, eye-tracking SHAP importance, and sentence-level PRPS
  trajectories across the five passages).
- `update_prp_publication_figures.py` — shared constants and ROC/PRPS helper
  functions imported by Figure 2.
- `plot_style.py` — shared publication style.

## Figure 3 — two-part correlation analysis

- `make_unified_figure2_subplots.py` — `make_figure3` generates the
  sentence-level and participant-level correlation figure and target FDR table.
- `plot_l2score_publication_corr_panels.py` — builds the correlation panels.
- `make_paper_figure_panels.py`, `plot_positive_negative_same_brain.py`,
  `plot_style.py` — shared panel, image, and style helpers.
- Statistics inputs:
  - `l2score_eye_raw_corr.py` — sentence-level PRPS × eye-movement correlations
    (including two-way cluster-robust inference).
  - `l2pro_relax_sentence_complexity_corr.py` — sentence-level PRPS × sentence
    complexity/linguistic features.
  - `subject_l2score_l2_indices_corr.py` — participant-level PRPS × L2 indices.
  - `l2pro_relax_l2score_behavior_corr.py` — participant-level PRPS × cognitive
    and L2-history measures.

## Figure 4 — fMRI results

- `make_unified_figure2_subplots.py` — `make_figure4` generates the whole-brain
  signed-T surface maps and across-passage ROI consistency figure.
- `make_figure4_zh.py` — Chinese Figure 4 version.
- `package_final_glm_exports.py` — packages thresholded SPM exports used by the
  figure scripts.
- `extract_spm_l2_cluster_results.py` — SPM cluster/peak extraction and brain
  result visualization.
- `plot_spm_report_nilearn_aal.py` — SPM result/brain visualization with AAL
  labeling.
- `plot_positive_negative_same_brain.py` — positive/negative surface plotting
  helpers.
- `supplement_label_site_top3_run_beta_behavior_corr.py` — generates the
  across-passage ROI beta table used for Figure 4B.

## Tables

See `../tables/README.md` for Table 1–2 source-code and output mapping.

## Run order

1. Produce main-model OOF predictions and PRPS score tables.
2. Run the correlation statistics scripts.
3. Run SPM first/second-level analyses and export the final SPM result folders.
4. Run `package_final_glm_exports.py` and
   `supplement_label_site_top3_run_beta_behavior_corr.py` for Figure 4 inputs.
5. Run `make_unified_figure_subplots.py` (Figure 2) and
   `make_unified_figure2_subplots.py` (Figures 3 and 4).
6. Optionally run `make_figure4_zh.py` and
   `collect_manuscript_figures_and_translate.py` for Chinese/collected versions.

Adapt the path constants at the top of each script to your local data/results
layout before running.
