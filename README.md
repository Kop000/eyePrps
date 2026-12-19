# Eye-Movement-Derived L2 Proficiency Representations and Neural Correlates During Naturalistic Reading

This repository provides the original research code used to train and evaluate the
sentence-sequence BiLSTM model, compute the Proficiency-Related Processing Score
(PRPS), and perform the behavioural, linguistic, interpretability, and fMRI/SPM
analyses reported in the paper.

## Overview

- **Dataset:** OpenNeuro Reading Brain dataset (`ds003988`; obtain the data from
  OpenNeuro under its original license and data-use terms).
- **Sample:** 56 participants were recorded; 54 participants with a valid primary
  L2-proficiency label were included in the final machine-learning analysis
  (lower-proficiency group *n* = 25, higher-proficiency group *n* = 29).
- **Task:** participants read five English expository science texts during
  simultaneous eye-tracking and fMRI.
- **Primary model:** a sentence-sequence bidirectional LSTM (BiLSTM) without
  attention, using four sentence-level eye-tracking measures
  (`TRIAL_DWELL_TIME`, `TRIAL_FIXATION_COUNT`, `Count_Regress_Out`, `Skip_Count`)
  and their missingness indicators.
- **Cross-validation:** repeated stratified subject-wise 5-fold cross-validation
  with five repeats/seeds (42, 43, 44, 45, 46). Hyperparameters were selected on
  the validation fold; held-out test folds were used for out-of-fold (OOF)
  predictions.
- **Reported main-model performance:** ROC-AUC 0.750 ± 0.052; balanced accuracy
  0.708 ± 0.058; macro F1 0.706 ± 0.063; accuracy 0.719 ± 0.053 (mean ± SD across
  the five repeats).
- **Derived score:** PRPS is computed from repeated held-out sentence-level
  class-1 probabilities.
- **Downstream analyses:** behavioural and linguistic correlations, SHAP-based
  interpretability, and SPM12 fMRI parametric-modulation analyses (first level,
  second level, cross-text, conjunction, and ROI follow-up).

## Repository structure

```text
.
├── README.md
├── requirements.txt
├── environment.yml
├── .gitignore
└── code/
    ├── src/
    │   ├── sentence_sequence_lstm.py       # final BiLSTM, repeated CV, SHAP, score export
    │   ├── data.py                         # eye-tracking preprocessing and dataset classes
    │   ├── constants.py                    # original configuration defaults
    │   ├── target_labels.py                # GSRT median-split label helper
    │   ├── experiment.py                   # original CLI dispatcher
    │   ├── sentence_sequence_downstream.py # baselines and PRPS helper
    │   ├── models.py, shap_analyzer.py, attention_analyzer.py, ...
    │   └── batch.sh                        # example SLURM invocation
    ├── baseline/                           # standalone baseline implementations/scripts
    ├── preprocessing/data_process/         # label and score aggregation scripts
    ├── behavior_linguistic/                # Table S1, PPVT audit, behaviour helpers
    ├── interpretability/                   # SHAP aggregation and plotting scripts
    ├── fmri_spm/
    │   ├── assert.py                       # PRPS/eye-tracking -> fMRI events and modulators
    │   ├── shell/                          # fMRIPrep and SPM job scripts
    │   └── matlab/                         # SPM12 first/second-level MATLAB code
    ├── analysis_code/                      # Figure 1–4 statistics/plotting code
    └── tables/                             # Table 1–2 code/output mapping notes
```

## Code modules

| Module                                           | Main code                                                                                                                                                                                                                         |
| ------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Eye-tracking preprocessing and labels            | `code/src/data.py`, `constants.py`, `target_labels.py`, `preprocessing/data_process/*.py`                                                                                                                                |
| BiLSTM model, training, and repeated CV          | `code/src/sentence_sequence_lstm.py`                                                                                                                                                                                     |
| Original launcher and options                    | `code/src/experiment.py`, `batch.sh`                                                                                                                                                                                     |
| Baselines (SVM, MLP, LightGBM, CNN, Transformer) | `code/src/sentence_sequence_downstream.py`, `code/baseline/*`                                                                                                                                                   |
| PRPS generation                                  | `sentence_sequence_lstm.py` (`_write_prediction_score_tables`), `sentence_sequence_downstream.py` (`write_processing_scores`)                                                                                                     |
| Behavioural and linguistic analyses              | `code/analysis_code/l2pro_relax_l2score_behavior_corr.py`, `l2pro_relax_sentence_complexity_corr.py`, `l2score_eye_raw_corr.py`, `subject_l2score_l2_indices_corr.py`                                                    |
| SHAP and interpretability                        | `sentence_sequence_lstm.py`, `shap_analyzer.py`, `analysis_code/make_unified_figure_subplots.py`, `interpretability/*`                                                                                                            |
| fMRI events and preprocessing                    | `code/fmri_spm/assert.py`, `shell/fmri_batch.sh`, `shell/run.sh`                                                                                                                                                         |
| SPM first/second-level analysis                  | `code/fmri_spm/matlab/*.m`, `shell/spm_*_job.sh`                                                                                                                                                                         |
| fMRI exports, ROI, and brain figures             | `code/analysis_code/extract_spm_l2_cluster_results.py`, `package_final_glm_exports.py`, `supplement_label_site_top3_run_beta_behavior_corr.py`, `plot_positive_negative_same_brain.py`, `plot_spm_report_nilearn_aal.py` |
| Manuscript figures                               | `code/analysis_code/` (Figure 1–4 scripts; see its README)                                                                                                                                                               |

## Data availability

Raw eye-tracking, behavioural, and fMRI data are **not** included in this
repository. The source dataset is available through OpenNeuro (`ds003988`) under
its original license and data-use terms. Participant identifiers and
participant-level workbooks are not redistributed.

The original code expects local data relative to the working directory:

```text
data/
├── L2/
│   ├── L2_Adult_eyetracking_split.xlsx   # Sheet1: sentence-level eye tracking
│   ├── L2_Adults_LHQ.xlsx                # language history questionnaire
│   └── lhq_labels.csv                    # OpenNeuroID + label_l2pro_relax
├── stimuli_info.xlsx                     # stimulus word table
└── fmri/
    └── ds003988/                         # BIDS inputs for fMRIPrep/SPM
```

Some scripts use path placeholders (`REPLACE_ME_PROJECT_ROOT`,
`REPLACE_ME_DATA_ROOT`) or configurable variables. Set these to your local
paths before running. No credentials, tokens, or private server paths are
included.

## Environment

### Python

Python 3.11 is recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
pip install -r requirements.txt
```

or with conda:

```bash
conda env create -f environment.yml
conda activate l2-prps-iscience
```

Main dependencies include `numpy`, `pandas`, `scipy`, `scikit-learn`, `torch`,
`matplotlib`, `seaborn`, `statsmodels`, `shap`, `nibabel`, `nilearn`,
`openpyxl`, `xlrd`, `tqdm`, and optional `lightgbm`.

### MATLAB, SPM, and fMRIPrep

- **MATLAB:** the original scripts were run with MATLAB R2023a (record the exact
  version used in your environment).
- **SPM:** SPM12 is required for first- and second-level fMRI analyses. SPM12 is
  third-party software and is not included; install it separately and set
  `SPM_DIR` / `SPM_PATH`.
- **fMRIPrep:** `fmri_batch.sh` runs fMRIPrep through Docker with
  `--output-spaces MNI152NLin2009cAsym:res-2 fsaverage6`, `--use-aroma`, and
  `--cifti-output 91k`. Record the exact fMRIPrep image tag/digest used for the
  reported results.
- **FreeSurfer:** a valid FreeSurfer license is required by fMRIPrep; no license
  file is included.

## Workflow

1. **Preprocessing**
   - Prepare the local files under `data/`.
   - Use `code/preprocessing/data_process/` scripts for label/score
     aggregation as needed.
   - Eye-tracking cleaning, label merging, missingness indicators, log
     transformation, and fold-specific outlier handling are implemented in
     `code/src/data.py`.
2. **Main BiLSTM and repeated cross-validation**
   - The final model and experiment runner are implemented in
     `code/src/sentence_sequence_lstm.py`
     (`run_sentence_sequence_experiment`).
   - The original launcher is `code/src/experiment.py`; see
     `code/src/batch.sh` for an example invocation.
   - The final sentence-level model uses bidirectional LSTM, no attention, four
     eye-tracking features plus four missingness indicators, and 5-fold
     cross-validation repeated with five seeds.
3. **Baselines**
   - `code/src/sentence_sequence_downstream.py` implements the
     same-fold SVM, MLP, LightGBM, CNN, and Transformer baselines.
   - `code/baseline/` retains the standalone baseline scripts.
4. **PRPS**
   - Original OOF score export is implemented in
     `sentence_sequence_lstm.py` (`_write_prediction_score_tables`).
   - `sentence_sequence_downstream.py` provides `write_processing_scores` for
     sentence/text/participant score tables.
   - Downstream behavioural and fMRI scripts consume the saved sentence-level
     PRPS tables.
5. **Behavioural, linguistic, and interpretability analyses**
   - Run the relevant scripts in `code/analysis_code/` and
     `code/interpretability/`.
   - Sentence-level PRPS-eye correlations use two-way cluster-robust inference
     in `l2score_eye_raw_corr.py`.
   - SHAP explanations are implemented in `sentence_sequence_lstm.py` and
     plotted in Figure 2 by `analysis_code/make_unified_figure_subplots.py`;
     additional SHAP aggregation/plotting helpers are in `interpretability/*`.
6. **fMRI / SPM analysis**
   - `fmri_batch.sh`: fMRIPrep preprocessing.
   - `assert.py`: build sentence events and parametric modulators from held-out
     PRPS predictions (the score is rank-transformed and z-scored within
     participant × run before writing the `modulation` column).
   - MATLAB: `performGLMAutoContrast.m` / `run_spm_glm.m` for first-level GLMs;
     `run_spm_second_level_*.m` for group, cross-text, subject-contrast, and
     conjunction analyses.
   - Python: `extract_spm_l2_cluster_results.py`,
     `package_final_glm_exports.py`, and the ROI/plotting scripts in
     `analysis_code/`.
7. **Figures and tables**
   - Figure 1: `export_figure1_assets.py` (SVG workflow drawing) and
     `fully_localize_figure1.py` (final asset localization).
   - Figure 2: `make_unified_figure_subplots.py`.
   - Figure 3: `make_unified_figure2_subplots.py` (`make_figure3`) with the
     correlation-statistics scripts in `code/analysis_code/`.
   - Figure 4: `make_unified_figure2_subplots.py` (`make_figure4`),
     `make_figure4_zh.py`, and the SPM export/plotting scripts in
     `code/analysis_code/`.
   - Table 1: main-model and baseline performance outputs generated by
     `sentence_sequence_lstm.py` and `sentence_sequence_downstream.py`; see
     `code/tables/README.md`.
   - Table 2: confirm the manuscript rows and map to the sensitivity/input
     switches in `experiment.py`, `models.py`, and `data.py`; see
     `code/tables/README.md`.

## Outputs

The original `sentence_sequence_lstm.py` runner writes:

- `folds/`: repeated participant-wise fold assignments;
- `predictions/`: sentence-, text-, and participant-level OOF predictions;
- `summary/`: per-repeat metrics, mean/SD summary, tuning candidates, selected
  parameters, and training history;
- `scores/`: sentence/text/participant OOF score tables and mean-across-repeats
  sentence scores;
- `figures/`, `shap/`, `logs/`, and `sentence_sequence_lstm_report.md`.

Correlation, fMRI export, and figure scripts write their outputs to
caller-specified result directories.
