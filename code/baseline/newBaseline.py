#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SVM Baseline with RFE
# Modified to align with project data format

import pandas as pd
import numpy as np
import math
import random
import argparse
import sys
import os
import copy
import json

from sklearn import svm
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import RFE
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.metrics import auc
from sklearn.metrics import RocCurveDisplay
import matplotlib.pyplot as plt
from datetime import datetime
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize

from constants import Config
from logger_config import logger
import constants as const
from pathlib import Path
import baseline_common as common_refactor
import tabular_baselines as tabular_refactor
import sequence_rnn as sequence_refactor
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    TORCH_AVAILABLE = True
except Exception:
    torch = None
    nn = None
    optim = None
    TORCH_AVAILABLE = False
try:
    from lightgbm import LGBMClassifier
    LIGHTGBM_AVAILABLE = True
except Exception:
    LGBMClassifier = None
    LIGHTGBM_AVAILABLE = False
try:
    import optuna
    OPTUNA_AVAILABLE = True
except Exception:
    optuna = None
    OPTUNA_AVAILABLE = False

parser = argparse.ArgumentParser(description="Run SVM Baseline for Dyslexia Classification (multi-label)")
parser.add_argument("--subjpred", dest="batch_subjects", action="store_true")
parser.add_argument("--textpred", dest="batch_subjects", action="store_false")
parser.add_argument("--test", dest="test", action="store_true", default=False, help="test in small dataset")
parser.add_argument("--label", dest="label", type=str, default="", help="Target label (optional, overrides default label list)")
parser.add_argument("--class-num", dest="class_num", type=int, default=2, help="Number of classes")
parser.add_argument("--mission", dest="mission", type=str, default="classification", choices=["classification", "prediction"], help="Type of prediction task")
parser.add_argument("--dataset", dest="dataset", type=str, default="L2", choices=["L1", "L2"], help="Dataset to use: L1 or L2")
parser.add_argument(
    "--data-root",
    dest="data_root",
    type=str,
    default=os.environ.get("EYE_DATA_ROOT", ""),
    help="Optional data root directory containing L1/ and L2/ (can also use EYE_DATA_ROOT env var)",
)
parser.add_argument(
    "--correct-root",
    dest="correct_root",
    type=str,
    default=os.environ.get("EYE_CORRECT_ROOT", ""),
    help="Optional correct_analysis root directory (can also use EYE_CORRECT_ROOT env var)",
)
parser.add_argument(
    "--labels-file",
    dest="labels_file",
    type=str,
    default=os.environ.get("EYE_LABELS_FILE", ""),
    help="Optional explicit path to lhq_labels.csv (can also use EYE_LABELS_FILE env var)",
)
parser.add_argument(
    "--output-root",
    dest="output_root",
    type=str,
    default=os.environ.get("EYE_NEWBASELINE_OUTPUT_ROOT", "./outputs/newbaseline"),
    help="Root directory to save baseline outputs (default: ./outputs/newbaseline)",
)
parser.add_argument(
    "--load-best-params",
    dest="load_best_params",
    type=str,
    default="",
    help="Optional best_params.json from a previous run. Skips inner tuning and reruns final folds.",
)
parser.add_argument(
    "--baseline-model",
    dest="baseline_model",
    type=str,
    default="all",
    choices=["svm", "svm_rfe", "mlp", "lightgbm", "lstm", "ahn_cnn", "transformer_encoder", "cnn_gru", "cnn_rnn", "all"],
    help="Baseline model to run",
)
parser.add_argument(
    "--sample-level",
    dest="sample_level",
    type=str,
    default="sentence",
    choices=["subject", "sentence"],
    help="Sample unit for baselines. sentence=(subj,text_id,sn), subject=subj only.",
)
parser.add_argument(
    "--smash",
    dest="smash",
    action="store_true",
    default=False,
    help="Filter to the selected text_id values and train one shared baseline on the combined subset.",
)
parser.add_argument(
    "--smash-runs",
    dest="smash_runs",
    type=str,
    default="",
    help="Comma-separated text_id values to combine for --smash. Defaults to all text_id values found after cleaning.",
)
parser.add_argument(
    "--smash-sequential",
    dest="smash_sequential",
    action="store_true",
    default=False,
    help="For --smash: train one shared model sequentially over text_id values (continual fine-tuning). "
         "Currently supported for torch-based sequence baselines only.",
)
parser.add_argument(
    "--use-optuna",
    dest="use_optuna",
    action="store_true",
    default=False,
    help="Use Optuna for hyperparameter search (for mlp/lightgbm/lstm).",
)
parser.add_argument(
    "--optuna-trials",
    dest="optuna_trials",
    type=int,
    default=20,
    help="Number of Optuna trials per outer fold when --use-optuna is enabled.",
)
parser.add_argument(
    "--rfe-step",
    dest="rfe_step",
    type=int,
    default=5,
    help="Number of features removed at each RFE iteration for legacy SVM baseline.",
)
parser.add_argument(
    "--fast-svm-rfe",
    dest="fast_svm_rfe",
    action="store_true",
    default=True,
    help="Use faster legacy SVM+RFE search defaults.",
)
parser.add_argument(
    "--full-svm-rfe",
    dest="fast_svm_rfe",
    action="store_false",
    help="Use the original heavier SVM+RFE search space.",
)
parser.set_defaults(batch_subjects=True)
args = parser.parse_args()

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(args.data_root) if args.data_root else Path("./data/")
CORRECT_ROOT = Path(args.correct_root) if args.correct_root else (PROJECT_ROOT / "correct_analysis")
LABELS_FILE = Path(args.labels_file) if args.labels_file else None
OUTPUT_ROOT = Path(args.output_root)
LOAD_BEST_PARAMS = Path(args.load_best_params) if args.load_best_params else None


def _pick_existing_path(candidates):
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError("None of the candidate paths exists:\n" + "\n".join(str(p) for p in candidates))


def _load_preset_best_params(label_name: str, model_name: str, n_folds: int):
    if LOAD_BEST_PARAMS is None:
        return None
    with open(LOAD_BEST_PARAMS, "r", encoding="utf-8") as f:
        payload = json.load(f)
    best_params = payload.get("best_params")
    if not isinstance(best_params, list):
        raise ValueError(f"{LOAD_BEST_PARAMS} does not contain a list field named 'best_params'.")
    if len(best_params) != n_folds:
        raise ValueError(
            f"{LOAD_BEST_PARAMS} has {len(best_params)} best-param entries, "
            f"but current CV has {n_folds} folds."
        )
    saved_model = payload.get("model")
    saved_label = payload.get("label")
    if saved_model and saved_model != model_name:
        logger.warning(f"Loading best params saved for model={saved_model}, current model={model_name}")
    if saved_label and saved_label != label_name:
        logger.warning(f"Loading best params saved for label={saved_label}, current label={label_name}")
    logger.info(f"Loaded preset best params from {LOAD_BEST_PARAMS}; inner tuning will be skipped.")
    return best_params

# 鍒濆鍖栧叏灞€閰嶇疆
config = Config()
config.batch_subjects = args.batch_subjects
config.test = args.test
config.label = args.label
config.num_test_subjects = 20
config.class_num = args.class_num
config.mission = args.mission
config.sample_level = args.sample_level

# 鏍规嵁鍛戒护琛屽弬鏁拌缃暟鎹泦绫诲瀷
if args.dataset == "L1":
    config.L1 = True
    config.L2 = False
    config.LHQ = False  
    config.label = "group1"
elif args.dataset == "L2":
    config.L1 = False
    config.L2 = True
    config.LHQ = True 
    if not config.label:
        config.label = "11.1 [Rating for current ability] Language 1"

# default labels to run when dataset=L2 and no explicit label provided
LABELS_TO_RUN = [
    "label_l2dom",
    "label_l2pro_relax",
    "GSRT Quotient",
]

np.random.seed(config.seed)
random.seed(config.seed)

NUM_FOLDS = 8
BATCH_SUBJECTS = config.batch_subjects
SAMPLE_LEVEL = args.sample_level
EXCLUDE_MISSING = False
ID = "subj"
GROUP = config.label
def _process_l2_data(sacc_file):
    """Process L2 data: prefer lhq_labels.csv as supervision source; fallback to LHQ raw table."""
    lang_col = config.label

    def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
        # Handle BOM + accidental leading/trailing spaces in headers.
        df = df.copy()
        df.columns = [str(c).replace("\ufeff", "").strip() for c in df.columns]
        return df

    # 1) Preferred path: directly use aggregate label table.
    label_paths = []
    if LABELS_FILE is not None:
        label_paths.append(LABELS_FILE)
    label_paths.extend(
        [
            # CORRECT_ROOT / "data" / "aggregate" / "lhq_labels.csv",
            # CORRECT_ROOT / "results" / "aggregate" / "lhq_labels.csv",
            CORRECT_ROOT / "data" / "L2" / "lhq_labels.csv",
            DATA_ROOT / "L2" / "lhq_labels.csv",
            DATA_ROOT / "aggregate" / "lhq_labels.csv",
            # PROJECT_ROOT / "correct_analysis" / "data" / "aggregate" / "lhq_labels.csv",
            # DATA_ROOT / "aggregate" / "lhq_labels.csv",
        ]
    )
    label_path = next((p for p in label_paths if p.exists()), None)
    merged_from_labels = False
    if label_path is not None:
        labels_df = _normalize_columns(pd.read_csv(label_path, dtype=str))
        if "OpenNeuroID" in labels_df.columns and lang_col in labels_df.columns:
            labels_df["OpenNeuroID"] = pd.to_numeric(labels_df["OpenNeuroID"], errors="coerce")
            labels_df = labels_df.dropna(subset=["OpenNeuroID"]).copy()
            labels_df["subj"] = labels_df["OpenNeuroID"].astype(int) + 52
            labels_df[lang_col] = pd.to_numeric(labels_df[lang_col], errors="coerce")
            labels_df = labels_df[["subj", lang_col]].drop_duplicates(subset=["subj"])
            sacc_file = pd.merge(sacc_file, labels_df, on="subj", how="left")
            merged_from_labels = True
            logger.info(f"Merged labels from {label_path} with column '{lang_col}', rows={len(labels_df)}")
        else:
            logger.warning(
                f"Label table found but missing required columns. "
                f"Have={list(labels_df.columns)}, need=['OpenNeuroID','{lang_col}']"
            )

    if not merged_from_labels and (str(lang_col).startswith("label_") or str(lang_col) == "GSRT Quotient"):
        raise FileNotFoundError(
            f"Cannot find a usable lhq_labels.csv for target '{lang_col}'. "
            f"Tried:\n" + "\n".join(str(p) for p in label_paths) +
            "\nYou can pass --labels-file /abs/path/lhq_labels.csv"
        )

    # 2) Fallback: use raw LHQ only when aggregate label table is unavailable/incomplete.
    if not merged_from_labels:
        l2_lhq_path = _pick_existing_path(
            [
                CORRECT_ROOT / "data" / "L2" / "L2_Adults_LHQComplete.csv",
                CORRECT_ROOT / "data" / "L2" / "L2_Adults_LHQ.tsv",
                DATA_ROOT / "L2" / "L2_Adults_LHQComplete.csv",
                DATA_ROOT / "L2" / "L2_Adults_LHQ.tsv",
            ]
        )
        l1_lang_col = "11.1 [Rating for current ability] Language 1"

        # Do NOT request lang_col via usecols: label_l2* columns are typically not in raw LHQ.
        try:
            LHQ = pd.read_csv(l2_lhq_path)
        except Exception:
            LHQ = pd.read_csv(l2_lhq_path, sep="\t")
        LHQ = _normalize_columns(LHQ)

        LHQ = LHQ.rename(columns={"OpenNeuroID": "subj"})
        if "subj" not in LHQ.columns:
            raise KeyError(
                f"Fallback LHQ file lacks OpenNeuroID/subj column: {l2_lhq_path}. "
                f"Columns={list(LHQ.columns)}"
            )
        LHQ["subj"] = pd.to_numeric(LHQ["subj"], errors="coerce")
        LHQ = LHQ.dropna(subset=["subj"])
        LHQ["subj"] = LHQ["subj"].astype(int) + 52

        # Fallback can only produce labels if the target column really exists in raw LHQ.
        if lang_col == l1_lang_col and lang_col in LHQ.columns:
            LHQ[lang_col] = LHQ[lang_col].map(
                lambda x: 1 if (isinstance(x, str) and "Chinese" in x) else
                (2 if (isinstance(x, str) and "English" in x) else x)
            )
        if lang_col not in LHQ.columns:
            raise KeyError(
                f"Target label '{lang_col}' not found in fallback LHQ file {l2_lhq_path}. "
                "Please provide it in lhq_labels.csv and pass --labels-file."
            )
        LHQ[lang_col] = pd.to_numeric(LHQ[lang_col], errors="coerce")

        LHQ = LHQ[["subj", lang_col]].drop_duplicates(subset=["subj"])
        sacc_file = pd.merge(sacc_file, LHQ, on="subj", how="left")
        logger.info(f"Fallback merge from {l2_lhq_path} with column '{lang_col}', rows={len(LHQ)}")
    
    # 涓ユ牸娓呮礂澶勭悊
    if config.strict_clean:
        mask_to_drop = (
            ((sacc_file['subj'] >= 53) & (sacc_file['subj'] <= 80) & (sacc_file[lang_col] == 1)) |
            ((sacc_file['subj'] >= 81) & (sacc_file['subj'] <= 108) & (sacc_file[lang_col] == 2))
        )
        sacc_file = sacc_file[~mask_to_drop]

        # 杈撳嚭鍓╀綑琚瘯淇℃伅
        remaining_subj = sorted(sacc_file['subj'].unique())
        logger.info(f"鍒犻櫎鍚庡墿浣欒锟? {remaining_subj}")
        logger.info(f"鍓╀綑琚瘯鎬绘暟: {len(remaining_subj)}")
    
    logger.info(f"merge LHQ/labels: {sacc_file.shape}")
    sacc_file = sacc_file.dropna(subset=["text_id", lang_col])
    
    return sacc_file
def clean_data(sacc_file, test=False):
    logger.info(f"clean before: {sacc_file.shape}")
    if config.L1 and config.demo:
        compreh_path = _pick_existing_path(
            [
                DATA_ROOT / "L2" / "L2_Adult_eyetracking_split.xlsx",
            ]
        )
        compreh = pd.read_excel(compreh_path, sheet_name="Sheet2")
        compreh = compreh.rename(columns={"ID": "subj"})
        sacc_file = sacc_file.merge(
            compreh[["subj", "gender", "Age", "PPVT Normed", "Raven鈥檚 Raw Scores", "Astronomy", "Engineer", "Environment", "Math", "Physics", "Technology"]],
            on="subj",
            how="left"
        )
        logger.info(f"merge compreh: {sacc_file.shape}")
        sacc_file = sacc_file.dropna(subset=["text_id", "PPVT Normed", "Raven鈥檚 Raw Scores", "Astronomy"])
    # 澶勭悊L2鏁版嵁
    if config.L2 and config.LHQ:
        sacc_file = _process_l2_data(sacc_file)
        
    if not (config.LHQ and config.demo):
        # 18锟?1鏁版嵁缂哄け锛泃ext_id\琛屼负鏈夌己锟?
        sacc_file = sacc_file.dropna(subset=["text_id"])
    logger.info(f"clean after dropna: {sacc_file.shape}")
    if test:
        sacc_file = sacc_file[sacc_file["subj"] <= config.num_test_subjects]
    if config.feature_level == "word":
        variables_to_fill = {
        "IA_RUN_COUNT": 0,
        "IA_DWELL_TIME": 0,
        'IA_FIRST_FIXATION_DURATION': 0,
        'IA_FIRST_FIXATION_TIME': 0,
        'IA_SECOND_FIXATION_TIME': 0,
        'IA_SECOND_FIXATION_DURATION': 0,
        'IA_THIRD_FIXATION_DURATION': 0,
        'IA_THIRD_FIXATION_TIME': 0,
        'IA_REGRESSION_IN_COUNT': 0,
        'IA_REGRESSION_OUT_COUNT': 0,
        'IA_REGRESSION_PATH_DURATION': 0,
        "TRIAL_DWELL_TIME": 0, 
        "TRIAL_FIXATION_COUNT": 0, 
        "TRIAL_IA_COUNT": 0,
        "TRIAL_INDEX": 0, 
        "Skip_Count": 0, 
        "Count_Regress_Out": 0,
        config.label: 0
        }
    else:
        variables_to_fill = {
        "TRIAL_DWELL_TIME": 0, 
        "TRIAL_FIXATION_COUNT": 0, 
        "TRIAL_IA_COUNT": 0,
        "TRIAL_INDEX": 0, 
        "Skip_Count": 0, 
        "Count_Regress_Out": 0,
        config.label: 0
        }
    # 鐗瑰緛缂哄け濉厖 
    for feature, fill_value in variables_to_fill.items():
        if feature not in sacc_file.columns:
            continue
        missing_mask = sacc_file[feature].isna() | (sacc_file[feature] == '.')
        indicator_col = f"{feature}_missing"
        if feature in config.features:
            sacc_file[indicator_col] = missing_mask.astype(int)
        if missing_mask.any():
            sacc_file.loc[missing_mask, feature] = fill_value
            logger.info(f"Filled {int(missing_mask.sum())} missing values in {feature} with {fill_value}")
        sacc_file[feature] = pd.to_numeric(sacc_file[feature], errors="coerce").fillna(fill_value)
    logger.info(f"subj num: {sacc_file['subj'].nunique()}")
    # 寮傚父鍊煎幓锟?- 瀵逛簬鐪煎姩鍊硷紝鍘婚櫎鏋佺寮傚父锟?
    numeric_features = [f for f in variables_to_fill.keys() if f in sacc_file.columns]
    
    before_outlier_removal = len(sacc_file)
    
    for feature in numeric_features:
        fill_value = variables_to_fill[feature]
        # 鍙闈炵己澶卞€艰繘琛屽紓甯稿€兼锟?
        indicator_col = f"{feature}_missing"
        if indicator_col in sacc_file.columns:
            non_missing_data = sacc_file[sacc_file[indicator_col] == 0]
        else:
            non_missing_data = sacc_file[sacc_file[feature] != fill_value]
        
        if len(non_missing_data) == 0:
            logger.info(f"Feature {feature}: all values are missing, skip outlier detection")
            continue
            
        # 瀵逛簬鐪煎姩鏃堕棿鐩稿叧鐗瑰緛锛堟寔缁椂闂淬€佹椂闂达級锛屽幓闄ゆ瀬绔ぇ鐨勫紓甯革拷?
        if 'DURATION' in feature or 'TIME' in feature:
            Q1 = non_missing_data[feature].quantile(0.25)
            Q3 = non_missing_data[feature].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 3 * IQR 
            upper_bound = Q3 + 3 * IQR  
            
            # 璁板綍寮傚父鍊兼暟閲忥紙鍙娴嬮潪缂哄け鍊间腑鐨勫紓甯稿€硷級
            outliers = non_missing_data[(non_missing_data[feature] < lower_bound) | (non_missing_data[feature] > upper_bound)]
            if len(outliers) > 0:
                logger.info(f"鐗瑰緛 {feature}: 鍙戠幇 {len(outliers)} 涓紓甯革拷?(鑼冨洿: {lower_bound:.2f} - {upper_bound:.2f})")
            
            # 鍘婚櫎寮傚父鍊硷紙淇濈暀缂哄け鍊硷級
            sacc_file = sacc_file[
                ~(
                    sacc_file.index.isin(non_missing_data.index)
                    & ((sacc_file[feature] < lower_bound) | (sacc_file[feature] > upper_bound))
                )
            ]
        
        # 瀵逛簬璁℃暟绫荤壒寰侊紙REGRESSION_COUNT锛夛紝鍘婚櫎鏋佺澶х殑锟?
        elif 'COUNT' in feature:
            # 璁℃暟绫荤壒寰侀€氬父鏈変笂闄愶紝鍘婚櫎瓒呰繃鍚堢悊鑼冨洿鐨勶拷?
            upper_limit = non_missing_data[feature].quantile(0.99)  # 鍘婚櫎99%鍒嗕綅鏁颁互涓婄殑锟?
            outliers = non_missing_data[non_missing_data[feature] > upper_limit]
            if len(outliers) > 0:
                logger.info(f"鐗瑰緛 {feature}: 鍙戠幇 {len(outliers)} 涓紓甯革拷?(涓婇檺: {upper_limit:.2f})")
            
            # 鍘婚櫎寮傚父鍊硷紙淇濈暀缂哄け鍊硷級
            sacc_file = sacc_file[
                ~(
                    sacc_file.index.isin(non_missing_data.index)
                    & (sacc_file[feature] > upper_limit)
                )
            ]
    
    # 璁板綍寮傚父鍊煎幓闄ゅ悗鐨勬暟鎹噺鍙樺寲
    after_outlier_removal = len(sacc_file)
    removed_outliers = before_outlier_removal - after_outlier_removal
    if removed_outliers > 0:
        logger.info(f"Outlier removal: removed {removed_outliers} rows, remaining {after_outlier_removal} rows")
        
    if config.mission == "classification":
        # 纭繚绫诲埆锟?0 寮€锟?
        # logger.info(f"group label min: {sacc_file[config.label].min()}")
        label_numeric = pd.to_numeric(sacc_file[config.label], errors="coerce")
        label_min = label_numeric.min()
        if pd.notna(label_min) and label_min >= 1:
            sacc_file[config.label] = label_numeric - 1
        assert pd.to_numeric(sacc_file[config.label], errors="coerce").min() >= 0, "Invalid group labels: negative values found"
    else:
        # 鏍囧噯鍖栫壒锟?
        # 鍥炲綊浠诲姟涓紝濡傛灉杈撳叆鐗瑰緛锛圶锛夊拰鐩爣鍊硷紙y锛夌殑鏁板€艰寖鍥村樊寮傚緢澶э紙渚嬪锛孹 鐨勫€煎湪 [0, 1] 鑼冨洿鍐咃紝锟?y 鐨勫€煎湪 [1000, 10000] 鑼冨洿鍐咃級锛屾ā鍨嬪彲鑳介毦浠ュ涔狅紝瀵艰嚧鎹熷け鍊奸潪甯稿ぇ锟?
        for feature in numeric_features:
            mean = sacc_file[feature].mean()
            std = sacc_file[feature].std()
            if std == 0:  # 閬垮厤闄や互 0
                std = 1
            sacc_file[feature] = (sacc_file[feature] - mean) / std
                
    original_count = len(sacc_file)
    
    # subj=1瀛樺湪閲嶅鍘婚噸
    if config.feature_level == "word":
        sacc_file = sacc_file.drop_duplicates(subset=["subj", "text_id", "sn", "wn"], keep="last")
    else:
        # 浠呬繚鐣欐瘡锟?subj,text_id 锟?sn=1 鐨勮;subj=1瀛樺湪閲嶅鍘婚噸
        # sacc_file = sacc_file[sacc_file["sn"] == 1]
        sacc_file = sacc_file.drop_duplicates(subset=["subj", "text_id", "sn"], keep="first")
    

    logger.info(f"Before dedup: {original_count} rows")
    logger.info(f"After dedup: {len(sacc_file)} rows")
    logger.info(f"clean after: {sacc_file.shape}")
    # logger.info(sacc_file["text_id"].value_counts())
    # 娓呮礂鍚庢爣绛句笌琚瘯鍒嗗竷妫€锟?
    try:
        label_col = config.label
        if label_col in sacc_file.columns:
            label_counts = sacc_file[label_col].value_counts(dropna=False)
            logger.info(f"Label distribution after cleaning:\n{label_counts.to_string()}")
            subj_label_summary = sacc_file.groupby('subj')[label_col].agg(['nunique', 'count'])
            subj_label_summary = subj_label_summary.rename(columns={'nunique': 'num_unique_labels', 'count': 'num_samples'})
            logger.info(f"Per-subject label summary (first 20 shown):\n{subj_label_summary.head(20).to_string()}")
    except Exception as e:
        logger.warning(f"Failed to compute label distribution summary: {e}")
    
    return sacc_file


def aggregate_data(data_df):
    """Aggregate data and compute means/stds for ET features."""
    missing_indicator_cols = [
        c for c in data_df.columns
        if c.endswith("_missing") and c[:-8] in config.features
    ]
    allowed_cols = [
        c for c in (config.features + missing_indicator_cols + [GROUP])
        if c in data_df.columns
    ]
    allowed_cols = list(dict.fromkeys(allowed_cols))
    numeric_data_df = data_df[allowed_cols].apply(pd.to_numeric, errors="coerce")
    if GROUP not in numeric_data_df.columns:
        raise KeyError(f"Target label column missing after preprocessing: {GROUP}")

    if BATCH_SUBJECTS:
        logger.info("Aggregating baseline features at subject level: (subj)")
        grouped_data = numeric_data_df.groupby(data_df[ID].to_numpy())
    else:
        logger.info("Aggregating baseline features at text prediction level: (subj, text_id, sn)")
        grouped_data = numeric_data_df.groupby(
            [
                data_df[ID].to_numpy(),
                pd.to_numeric(data_df["text_id"], errors="coerce").to_numpy(),
                pd.to_numeric(data_df["sn"], errors="coerce").to_numpy(),
            ]
        )

    means = grouped_data.mean()
    stds = grouped_data.std()
    feature_group_df = means.join(stds, lsuffix="_mean", rsuffix="_std")
    return feature_group_df


def dataframe_to_vecs(data_df, folds):
    feature_folds = []
    label_folds = []
    data_df = data_df.copy()
    # get subj column
    if BATCH_SUBJECTS:
        data_df[ID] = data_df.index
    else:
        all_subj_text_sent = data_df.index.to_numpy()
        data_df[ID] = [subj_text_sent[0] for subj_text_sent in all_subj_text_sent]
    # drop the group_mean and the group_std from the features
    # feature_df = data_df.drop(['group_mean', 'group_std'], axis=1)
    for _, fold in enumerate(folds):
        fold_data = data_df[data_df[ID].isin(fold)]
        # Extract features and labels
        features_df = fold_data.drop([GROUP+'_mean', GROUP+'_std', ID], axis=1)
        # Replace any remaining NaN/inf values with 0
        features_df = features_df.replace([np.inf, -np.inf], np.nan).fillna(0)
        feature_folds.append(features_df.to_numpy())
        
        labels_df = fold_data[[GROUP+'_mean']]
        # Replace any remaining NaN/inf values in labels with 0
        labels_df = labels_df.replace([np.inf, -np.inf], np.nan).fillna(0)
        label_folds.append(labels_df.to_numpy().transpose().flatten())
    return feature_folds, label_folds


def get_train_dev_test_splits(n_folds, i_test, j_dev, feature_splits, label_splits):
    counter = 0
    test_features = np.nan_to_num(feature_splits[i_test].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    test_labels = np.nan_to_num(label_splits[i_test].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)

    dev_features = np.nan_to_num(feature_splits[j_dev].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    dev_labels = np.nan_to_num(label_splits[j_dev].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)

    train_labels = np.array([])
    for idx, elem in enumerate(feature_splits):
        if idx != i_test and idx != j_dev:
            elem = np.nan_to_num(elem.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
            if counter == 0:
                train_features = elem
                counter += 1
            else:
                train_features = np.concatenate((train_features, elem), axis=0)

    for idx, elem in enumerate(label_splits):
        if idx != i_test and idx != j_dev:
            elem = np.nan_to_num(elem.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
            train_labels = np.concatenate((train_labels, elem), axis=0)

    return train_features, dev_features, test_features, train_labels, dev_labels, test_labels


def svm_model(train_features, train_labels, param):
    # Clean the training features and labels to remove any NaN or infinite values
    train_features = np.array(train_features, dtype=np.float64)
    train_labels = np.array(train_labels, dtype=np.float64)
    
    # Replace any NaN or infinite values with 0
    train_features = np.nan_to_num(train_features, nan=0.0, posinf=0.0, neginf=0.0)
    train_labels = np.nan_to_num(train_labels, nan=0.0, posinf=0.0, neginf=0.0)
    
    classifier = svm.SVC(kernel='linear', C=param, probability=False)
    classifier.fit(train_features, train_labels)
    return classifier


def rfe_model(train_features, train_labels, param, n_features):
    # Clean the training features and labels to remove any NaN or infinite values
    train_features = np.array(train_features, dtype=np.float64)
    train_labels = np.array(train_labels, dtype=np.float64)
    
    # Replace any NaN or infinite values with 0
    train_features = np.nan_to_num(train_features, nan=0.0, posinf=0.0, neginf=0.0)
    train_labels = np.nan_to_num(train_labels, nan=0.0, posinf=0.0, neginf=0.0)
    
    # define the classifier model
    classifier = svm.SVC(kernel='linear', C=param, probability=False)

    # recursive feature selection
    selector = RFE(classifier, n_features_to_select=n_features, step=max(1, args.rfe_step))
    selector = selector.fit(train_features, train_labels)

    return selector

def evaluate(model, features, labels):
    pred = model.predict(features)
    recall = recall_score(labels, pred, average='macro', zero_division=0) 
    precision = precision_score(labels, pred, average='macro', zero_division=0) 
    f1 = f1_score(labels, pred, average='macro', zero_division=0)  
    accuracy = accuracy_score(labels, pred)
    return [accuracy, precision, recall, f1]


SUSPICIOUS_TEXT_FEATURE_TOKENS = ("word", "text", "sentence", "paragraph", "token", "embedding", "bert", "roberta")
SEQUENCE_ORDER_COLUMNS = ["wn", "word_id", "IA_ID", "CURRENT_FIX_INDEX", "fixation_index", "TRIAL_INDEX"]


def _effective_sample_level():
    return "sentence" if SAMPLE_LEVEL == "sentence" else "subject"


def _sanitize_eye_feature_names(candidate_features):
    """Keep eye-movement features only and warn on suspicious text-like columns."""
    selected = []
    for feature in candidate_features:
        if feature not in selected and feature in config.features:
            feature_lower = str(feature).lower()
            if any(token in feature_lower for token in SUSPICIOUS_TEXT_FEATURE_TOKENS):
                logger.warning(f"Skipping suspicious text-like feature column: {feature}")
                continue
            selected.append(feature)
    return selected


def _resolve_group_label(group_df, sample_id):
    """Resolve a single label for one grouped sample with warnings on conflicts."""
    label_series = pd.to_numeric(group_df[config.label], errors="coerce").dropna()
    if label_series.empty:
        raise ValueError(f"Sample {sample_id} has no valid label in column {config.label}")
    unique_labels = label_series.unique()
    if len(unique_labels) == 1:
        return int(unique_labels[0])
    logger.warning(f"Non-unique labels found for sample {sample_id}: {unique_labels.tolist()}")
    mode_values = label_series.mode(dropna=True)
    if len(mode_values) == 1:
        return int(mode_values.iloc[0])
    return int(label_series.iloc[0])


def prepare_sentence_level_aggregate(data_df):
    """
    Build sentence-level aggregate eye-movement features.

    Each sample is one (subj, text_id, sn).
    Only eye-movement features are used.
    No text stimulus features, word embeddings, or language-model features are used.
    """
    group_cols = ["subj", "text_id", "sn"]
    missing_cols = [c for c in group_cols if c not in data_df.columns]
    if missing_cols:
        raise KeyError(f"Sentence-level aggregate requires columns: {missing_cols}")

    feature_names = _sanitize_eye_feature_names([f for f in config.features if f in data_df.columns])
    logger.info(f"Global aggregate features used: {feature_names}")
    if not feature_names:
        raise ValueError("No usable eye-movement features found for sentence-level aggregation")

    rows = []
    grouped = data_df.groupby(group_cols, sort=False, dropna=False)
    for sample_id, group_df in grouped:
        row = {"subj": sample_id[0], "text_id": sample_id[1], "sn": sample_id[2]}
        row["label"] = _resolve_group_label(group_df, sample_id)
        for feature in feature_names:
            values = pd.to_numeric(group_df[feature], errors="coerce")
            row[f"{feature}_mean"] = float(values.mean()) if values.notna().any() else np.nan
            row[f"{feature}_std"] = float(values.std()) if values.notna().any() else np.nan
            row[f"{feature}_min"] = float(values.min()) if values.notna().any() else np.nan
            row[f"{feature}_max"] = float(values.max()) if values.notna().any() else np.nan
            row[f"{feature}_count"] = int(values.notna().sum())
        rows.append(row)
    return pd.DataFrame(rows)


def prepare_subject_level_aggregate(data_df):
    """Build subject-level aggregate eye-movement features using only config.features."""
    feature_names = _sanitize_eye_feature_names([f for f in config.features if f in data_df.columns])
    rows = []
    grouped = data_df.groupby("subj", sort=False, dropna=False)
    for subj, group_df in grouped:
        row = {"subj": subj}
        row["label"] = _resolve_group_label(group_df, ("subj", subj))
        for feature in feature_names:
            values = pd.to_numeric(group_df[feature], errors="coerce")
            row[f"{feature}_mean"] = float(values.mean()) if values.notna().any() else np.nan
            row[f"{feature}_std"] = float(values.std()) if values.notna().any() else np.nan
            row[f"{feature}_min"] = float(values.min()) if values.notna().any() else np.nan
            row[f"{feature}_max"] = float(values.max()) if values.notna().any() else np.nan
            row[f"{feature}_count"] = int(values.notna().sum())
        rows.append(row)
    logger.info(f"Global aggregate features used: {feature_names}")
    return pd.DataFrame(rows)


def dataframe_to_sentence_vecs(data_df):
    """Convert an aggregate dataframe into numpy arrays for subject-wise CV."""
    id_cols = ["subj", "text_id", "sn", "label"]
    feature_names = [c for c in data_df.columns if c not in id_cols]
    X = data_df[feature_names].to_numpy(dtype=np.float64)
    y = data_df["label"].to_numpy(dtype=np.int64)
    subject_ids = data_df["subj"].to_numpy()
    sample_ids = [
        (row["subj"], row["text_id"], row["sn"]) if "text_id" in data_df.columns else (row["subj"],)
        for _, row in data_df[["subj"] + [c for c in ("text_id", "sn") if c in data_df.columns]].iterrows()
    ]
    return X, y, subject_ids, sample_ids, feature_names


def sequence_to_folds(subject_ids, folds):
    """Map subject-wise folds to sample indices."""
    return [np.where(np.isin(subject_ids, np.asarray(fold)))[0] for fold in folds]


def compute_auc_binary_or_multiclass(y_true, y_score, num_classes):
    """Compute binary or macro-OVR AUC with safe fallback to NaN."""
    try:
        score = np.asarray(y_score)
        if num_classes <= 2:
            if score.ndim == 2 and score.shape[1] >= 2:
                return float(roc_auc_score(y_true, score[:, 1]))
            if score.ndim == 1:
                return float(roc_auc_score(y_true, score))
            raise ValueError(f"Unexpected binary y_score shape: {score.shape}")
        y_true_bin = label_binarize(y_true, classes=np.arange(num_classes))
        return float(roc_auc_score(y_true_bin, score, average="macro", multi_class="ovr"))
    except Exception as exc:
        logger.warning(f"Unable to compute AUC for current fold: {exc}")
        return float("nan")


def compute_metrics(y_true, y_pred, y_score, num_classes):
    """Compute a unified metric dictionary for all baselines."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "auc_macro": compute_auc_binary_or_multiclass(y_true, y_score, num_classes),
    }


def _log_split_diagnostics(train_subjects, dev_subjects, test_subjects, y_train, y_dev, y_test, prefix):
    """Log fold sizes and check subject leakage explicitly."""
    assert set(train_subjects).isdisjoint(set(test_subjects))
    assert set(train_subjects).isdisjoint(set(dev_subjects))
    assert set(dev_subjects).isdisjoint(set(test_subjects))
    logger.info(
        f"{prefix} subjects train/dev/test = "
        f"{len(train_subjects)}/{len(dev_subjects)}/{len(test_subjects)}"
    )
    logger.info(
        f"{prefix} samples train/dev/test = "
        f"{len(y_train)}/{len(y_dev)}/{len(y_test)}"
    )
    logger.info(
        f"{prefix} label distribution train={pd.Series(y_train).value_counts().to_dict()} "
        f"dev={pd.Series(y_dev).value_counts().to_dict()} "
        f"test={pd.Series(y_test).value_counts().to_dict()}"
    )


def _tabular_param_grid(model_name, n_features):
    if model_name == "svm":
        return [{"C": c} for c in (0.1, 1.0, 10.0)]
    if model_name == "svm_rfe":
        max_features = max(1, min(n_features, 16))
        candidate_counts = sorted(set([min(max_features, x) for x in (4, 8, 12, 16)]))
        grid = []
        for c in (0.1, 1.0, 10.0):
            for n_select in candidate_counts:
                grid.append({"C": c, "n_features_to_select": n_select})
        return grid
    return _get_param_grid(model_name)


def _build_tabular_model(model_name, param):
    if model_name == "svm":
        return svm.SVC(kernel="linear", C=param.get("C", 1.0), probability=True, random_state=config.seed)
    if model_name == "svm_rfe":
        estimator = svm.SVC(kernel="linear", C=param.get("C", 1.0), probability=True, random_state=config.seed)
        return RFE(
            estimator=estimator,
            n_features_to_select=param.get("n_features_to_select", 8),
            step=max(1, args.rfe_step),
        )
    return _build_model(model_name, param)


def _fit_tabular_preprocessor(X_train):
    """Fit train-only imputer and scaler for aggregate features."""
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_train_imp = imputer.fit_transform(X_train)
    X_train_scaled = scaler.fit_transform(X_train_imp)
    return imputer, scaler, X_train_scaled


def _transform_tabular(X, imputer, scaler):
    X_imp = imputer.transform(X)
    return scaler.transform(X_imp)


def nested_cv_tabular(X, y, subject_ids, folds, model_name, param_grid):
    """Run subject-wise nested CV for tabular baselines."""
    fold_metrics = []
    best_params = []
    num_classes = max(int(np.max(y)) + 1, len(np.unique(y)))

    for i_test, test_subjects in enumerate(folds):
        best_param = None
        best_score = -np.inf
        for param in param_grid:
            inner_scores = []
            for j_dev, dev_subjects in enumerate(folds):
                if j_dev == i_test:
                    continue
                train_subjects = [s for k, fold in enumerate(folds) if k not in (i_test, j_dev) for s in fold]
                train_mask = np.isin(subject_ids, train_subjects)
                dev_mask = np.isin(subject_ids, dev_subjects)
                if not train_mask.any() or not dev_mask.any():
                    continue
                X_train, y_train = X[train_mask], y[train_mask]
                X_dev, y_dev = X[dev_mask], y[dev_mask]
                imputer, scaler, X_train_scaled = _fit_tabular_preprocessor(X_train)
                X_dev_scaled = _transform_tabular(X_dev, imputer, scaler)
                model = _build_tabular_model(model_name, param)
                model.fit(X_train_scaled, y_train)
                y_pred = model.predict(X_dev_scaled)
                y_score = _get_ovr_scores(model, X_dev_scaled)
                metrics = compute_metrics(y_dev, y_pred, y_score, num_classes)
                inner_scores.append(metrics["f1_macro"])
            if inner_scores:
                mean_score = float(np.mean(inner_scores))
                if mean_score > best_score:
                    best_score = mean_score
                    best_param = param
        if best_param is None:
            best_param = param_grid[0]
        best_params.append(best_param)

        dev_fold_idx = (i_test + 1) % len(folds)
        dev_subjects = folds[dev_fold_idx]
        train_subjects = [s for k, fold in enumerate(folds) if k not in (i_test, dev_fold_idx) for s in fold]
        test_subjects = folds[i_test]
        train_mask = np.isin(subject_ids, train_subjects)
        dev_mask = np.isin(subject_ids, dev_subjects)
        test_mask = np.isin(subject_ids, test_subjects)
        X_train, y_train = X[train_mask], y[train_mask]
        X_dev, y_dev = X[dev_mask], y[dev_mask]
        X_test, y_test = X[test_mask], y[test_mask]
        _log_split_diagnostics(train_subjects, dev_subjects, test_subjects, y_train, y_dev, y_test, f"[{model_name}] fold {i_test + 1}")

        imputer, scaler, X_train_scaled = _fit_tabular_preprocessor(X_train)
        X_test_scaled = _transform_tabular(X_test, imputer, scaler)
        model = _build_tabular_model(model_name, best_param)
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        y_score = _get_ovr_scores(model, X_test_scaled)
        metrics = compute_metrics(y_test, y_pred, y_score, num_classes)
        metrics["fold"] = i_test + 1
        metrics["best_params"] = json.dumps(best_param, ensure_ascii=False)
        fold_metrics.append(metrics)

    return fold_metrics, best_params


def prepare_sentence_level_sequences(data_df):
    """
    Convert cleaned long-format eye-tracking dataframe into sentence-level sequences.

    Each sample is one (subj, text_id, sn).
    Each sequence consists only of eye-movement features.
    No textual stimulus, word embedding, RoBERTa/BERT, or language-model features are used.
    """
    feature_names = _sanitize_eye_feature_names([f for f in config.features if f in data_df.columns])
    logger.info(f"Sequence features used: {feature_names}")
    if not feature_names:
        raise ValueError("No usable eye-movement sequence features found")

    agg_df = prepare_sentence_level_aggregate(data_df)
    global_feature_names = [c for c in agg_df.columns if c not in ["subj", "text_id", "sn", "label"]]
    global_lookup = {
        (row.subj, row.text_id, row.sn): row[global_feature_names].to_numpy(dtype=np.float64)
        for row in agg_df.itertuples(index=False)
    }

    order_cols = [col for col in SEQUENCE_ORDER_COLUMNS if col in data_df.columns]
    if not order_cols:
        logger.warning("No explicit sequence order column found; keeping original row order within each sentence")

    X_seq_list = []
    X_global = []
    y = []
    subject_ids = []
    sample_ids = []
    lengths = []

    grouped = data_df.groupby(["subj", "text_id", "sn"], sort=False, dropna=False)
    for sample_id, group_df in grouped:
        ordered_df = group_df.sort_values(order_cols, kind="stable") if order_cols else group_df
        seq = ordered_df[feature_names].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
        if len(seq) == 0:
            continue
        X_seq_list.append(seq)
        X_global.append(global_lookup[sample_id])
        y.append(_resolve_group_label(group_df, sample_id))
        subject_ids.append(sample_id[0])
        sample_ids.append(sample_id)
        lengths.append(len(seq))

    return (
        X_seq_list,
        np.asarray(X_global, dtype=np.float64),
        np.asarray(y, dtype=np.int64),
        np.asarray(subject_ids),
        sample_ids,
        np.asarray(lengths, dtype=np.int64),
        feature_names,
        global_feature_names,
    )


if TORCH_AVAILABLE:
    class SequenceDataset(torch.utils.data.Dataset):
        """Dataset for variable-length sentence eye-movement sequences."""
        def __init__(self, X_seq, X_global, y):
            self.X_seq = X_seq
            self.X_global = X_global
            self.y = y

        def __len__(self):
            return len(self.X_seq)

        def __getitem__(self, idx):
            x_global = None if self.X_global is None else self.X_global[idx]
            y_value = None if self.y is None else self.y[idx]
            return self.X_seq[idx], x_global, y_value


    def collate_padded(batch):
        """Pad variable-length sequences with zeros."""
        x_seq_list, x_global_list, y_list = zip(*batch)
        lengths = torch.tensor([len(x) for x in x_seq_list], dtype=torch.long)
        max_len = int(lengths.max().item())
        feat_dim = x_seq_list[0].shape[1]
        x_seq_padded = torch.zeros((len(batch), max_len, feat_dim), dtype=torch.float32)
        for i, seq in enumerate(x_seq_list):
            seq_tensor = torch.as_tensor(seq, dtype=torch.float32)
            x_seq_padded[i, :seq_tensor.shape[0], :] = seq_tensor
        x_global = None
        if x_global_list[0] is not None:
            x_global = torch.as_tensor(np.asarray(x_global_list, dtype=np.float32), dtype=torch.float32)
        y = None
        if y_list[0] is not None:
            y = torch.as_tensor(np.asarray(y_list, dtype=np.int64), dtype=torch.long)
        return x_seq_padded, lengths, x_global, y


    class BEyeLSTMNoTextLike(nn.Module):
        """BiLSTM over sentence eye-movement sequences without any text input."""
        def __init__(
            self,
            seq_input_dim,
            global_input_dim=0,
            num_classes=2,
            hidden_dim=64,
            num_layers=1,
            bidirectional=True,
            dropout=0.3,
        ):
            super().__init__()
            lstm_dropout = dropout if num_layers > 1 else 0.0
            self.lstm = nn.LSTM(
                input_size=seq_input_dim,
                hidden_size=hidden_dim,
                num_layers=num_layers,
                batch_first=True,
                bidirectional=bidirectional,
                dropout=lstm_dropout,
            )
            self.dropout = nn.Dropout(dropout)
            lstm_out_dim = hidden_dim * (2 if bidirectional else 1)
            head_input_dim = lstm_out_dim + global_input_dim
            self.classifier = nn.Sequential(
                nn.Linear(head_input_dim, 64),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(64, num_classes),
            )

        def forward(self, x_seq, lengths, x_global=None):
            packed = nn.utils.rnn.pack_padded_sequence(
                x_seq, lengths.cpu(), batch_first=True, enforce_sorted=False
            )
            packed_out, _ = self.lstm(packed)
            lstm_out, _ = nn.utils.rnn.pad_packed_sequence(packed_out, batch_first=True)
            mask = (torch.arange(lstm_out.size(1), device=lengths.device)[None, :] < lengths[:, None]).unsqueeze(-1)
            masked_out = lstm_out * mask
            pooled = masked_out.sum(dim=1) / lengths.clamp(min=1).unsqueeze(1)
            pooled = self.dropout(pooled)
            if x_global is not None:
                pooled = torch.cat([pooled, x_global], dim=1)
            return self.classifier(pooled)
else:
    SequenceDataset = None
    collate_padded = None
    BEyeLSTMNoTextLike = None


def fit_sequence_scaler(X_seq_train):
    """Fit a train-only scaler over all valid time steps."""
    stacked = np.concatenate([seq for seq in X_seq_train if len(seq) > 0], axis=0)
    mean = stacked.mean(axis=0)
    std = stacked.std(axis=0)
    std[std == 0] = 1.0
    return {"mean": mean, "std": std}


def transform_sequence_list(X_seq_list, scaler):
    """Apply a fitted scaler to each variable-length sequence."""
    return [((seq - scaler["mean"]) / scaler["std"]).astype(np.float32) for seq in X_seq_list]


def _compute_class_weights(y_train, num_classes):
    counts = np.bincount(y_train, minlength=num_classes).astype(np.float32)
    counts[counts == 0] = 1.0
    weights = counts.sum() / (num_classes * counts)
    return weights


def train_sequence_model(
    X_seq_train, X_global_train, y_train,
    X_seq_dev, X_global_dev, y_dev,
    params,
    num_classes,
    seed,
):
    """Train a sentence-level BiLSTM using train/dev split and early stopping."""
    if not TORCH_AVAILABLE:
        raise ImportError("PyTorch is not installed in current environment")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    model = BEyeLSTMNoTextLike(
        seq_input_dim=X_seq_train[0].shape[1],
        global_input_dim=0 if X_global_train is None else X_global_train.shape[1],
        num_classes=num_classes,
        hidden_dim=params.get("hidden_dim", 64),
        num_layers=params.get("num_layers", 1),
        bidirectional=params.get("bidirectional", True),
        dropout=params.get("dropout", 0.3),
    )
    optimizer = optim.Adam(
        model.parameters(),
        lr=params.get("lr", 1e-3),
        weight_decay=params.get("weight_decay", 1e-5),
    )
    class_weights = torch.tensor(_compute_class_weights(y_train, num_classes), dtype=torch.float32)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    train_loader = torch.utils.data.DataLoader(
        SequenceDataset(X_seq_train, X_global_train, y_train),
        batch_size=params.get("batch_size", 32),
        shuffle=True,
        collate_fn=collate_padded,
    )
    dev_loader = torch.utils.data.DataLoader(
        SequenceDataset(X_seq_dev, X_global_dev, y_dev),
        batch_size=max(params.get("batch_size", 32), 32),
        shuffle=False,
        collate_fn=collate_padded,
    )

    best_state = None
    best_score = -np.inf
    patience = params.get("patience", 6)
    epochs_without_improve = 0

    for _ in range(params.get("epochs", 50)):
        model.train()
        for x_seq, lengths, x_global, y_batch in train_loader:
            optimizer.zero_grad()
            logits = model(x_seq, lengths, x_global)
            loss = criterion(logits, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            optimizer.step()

        model.eval()
        dev_pred, dev_score = predict_sequence_model(model, X_seq_dev, X_global_dev, batch_size=64)
        dev_metrics = compute_metrics(y_dev, dev_pred, dev_score, num_classes)
        monitor = dev_metrics["f1_macro"]
        if monitor > best_score:
            best_score = monitor
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improve = 0
        else:
            epochs_without_improve += 1
            if epochs_without_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model


def predict_sequence_model(model, X_seq, X_global, batch_size=64):
    """Predict labels and probabilities for a sequence model."""
    loader = torch.utils.data.DataLoader(
        SequenceDataset(X_seq, X_global, np.zeros(len(X_seq), dtype=np.int64)),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_padded,
    )
    all_probs = []
    with torch.no_grad():
        for x_seq, lengths, x_global, _ in loader:
            logits = model(x_seq, lengths, x_global)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            all_probs.append(probs)
    y_score = np.concatenate(all_probs, axis=0)
    y_pred = np.argmax(y_score, axis=1)
    return y_pred, y_score


def _get_sequence_param_grid():
    return [
        {"hidden_dim": 32, "dropout": 0.2, "lr": 1e-3, "batch_size": 32, "epochs": 40, "patience": 6},
        {"hidden_dim": 64, "dropout": 0.3, "lr": 1e-3, "batch_size": 32, "epochs": 50, "patience": 6},
        {"hidden_dim": 128, "dropout": 0.3, "lr": 5e-4, "batch_size": 16, "epochs": 60, "patience": 8},
    ]


def nested_cv_sequence(
    X_seq_list,
    X_global,
    y,
    subject_ids,
    folds,
    param_grid,
    use_optuna=False,
):
    """Run subject-wise nested CV for the sentence-level BiLSTM baseline."""
    if not TORCH_AVAILABLE:
        raise ImportError("PyTorch is not installed in current environment")
    fold_metrics = []
    best_params = []
    num_classes = max(int(np.max(y)) + 1, len(np.unique(y)))

    for i_test, test_subjects in enumerate(folds):
        best_param = None
        best_score = -np.inf
        for param in param_grid:
            inner_scores = []
            for j_dev, dev_subjects in enumerate(folds):
                if j_dev == i_test:
                    continue
                train_subjects = [s for k, fold in enumerate(folds) if k not in (i_test, j_dev) for s in fold]
                train_idx = np.where(np.isin(subject_ids, train_subjects))[0]
                dev_idx = np.where(np.isin(subject_ids, dev_subjects))[0]
                if len(train_idx) == 0 or len(dev_idx) == 0:
                    continue
                X_seq_train = [X_seq_list[idx] for idx in train_idx]
                X_seq_dev = [X_seq_list[idx] for idx in dev_idx]
                seq_scaler = fit_sequence_scaler(X_seq_train)
                X_seq_train_scaled = transform_sequence_list(X_seq_train, seq_scaler)
                X_seq_dev_scaled = transform_sequence_list(X_seq_dev, seq_scaler)

                global_imputer = SimpleImputer(strategy="median")
                global_scaler = StandardScaler()
                X_global_train_scaled = global_scaler.fit_transform(global_imputer.fit_transform(X_global[train_idx]))
                X_global_dev_scaled = global_scaler.transform(global_imputer.transform(X_global[dev_idx]))

                model = train_sequence_model(
                    X_seq_train_scaled, X_global_train_scaled, y[train_idx],
                    X_seq_dev_scaled, X_global_dev_scaled, y[dev_idx],
                    param, num_classes, config.seed,
                )
                y_pred, y_score = predict_sequence_model(model, X_seq_dev_scaled, X_global_dev_scaled)
                inner_scores.append(compute_metrics(y[dev_idx], y_pred, y_score, num_classes)["f1_macro"])
            if inner_scores:
                mean_score = float(np.mean(inner_scores))
                if mean_score > best_score:
                    best_score = mean_score
                    best_param = param
        if best_param is None:
            best_param = param_grid[0]
        best_params.append(best_param)

        dev_fold_idx = (i_test + 1) % len(folds)
        dev_subjects = folds[dev_fold_idx]
        train_subjects = [s for k, fold in enumerate(folds) if k not in (i_test, dev_fold_idx) for s in fold]
        test_subjects = folds[i_test]
        train_idx = np.where(np.isin(subject_ids, train_subjects))[0]
        dev_idx = np.where(np.isin(subject_ids, dev_subjects))[0]
        test_idx = np.where(np.isin(subject_ids, test_subjects))[0]
        _log_split_diagnostics(
            train_subjects, dev_subjects, test_subjects,
            y[train_idx], y[dev_idx], y[test_idx],
            f"[bilstm] fold {i_test + 1}"
        )

        X_seq_train = [X_seq_list[idx] for idx in train_idx]
        X_seq_test = [X_seq_list[idx] for idx in test_idx]
        seq_scaler = fit_sequence_scaler(X_seq_train)
        X_seq_train_scaled = transform_sequence_list(X_seq_train, seq_scaler)
        X_seq_test_scaled = transform_sequence_list(X_seq_test, seq_scaler)

        global_imputer = SimpleImputer(strategy="median")
        global_scaler = StandardScaler()
        X_global_train_scaled = global_scaler.fit_transform(global_imputer.fit_transform(X_global[train_idx]))
        X_global_test_scaled = global_scaler.transform(global_imputer.transform(X_global[test_idx]))

        X_seq_dev_final = [X_seq_list[idx] for idx in dev_idx]
        X_seq_dev_final_scaled = transform_sequence_list(X_seq_dev_final, seq_scaler)
        X_global_dev_final_scaled = global_scaler.transform(global_imputer.transform(X_global[dev_idx]))

        model = train_sequence_model(
            X_seq_train_scaled, X_global_train_scaled, y[train_idx],
            X_seq_dev_final_scaled, X_global_dev_final_scaled, y[dev_idx],
            best_param, num_classes, config.seed,
        )
        y_pred, y_score = predict_sequence_model(model, X_seq_test_scaled, X_global_test_scaled)
        metrics = compute_metrics(y[test_idx], y_pred, y_score, num_classes)
        metrics["fold"] = i_test + 1
        metrics["best_params"] = json.dumps(best_param, ensure_ascii=False)
        fold_metrics.append(metrics)

    return fold_metrics, best_params


def _fold_metrics_to_summary(fold_metrics, label_name, model_name):
    """Aggregate fold metrics into mean/std summary rows."""
    df = pd.DataFrame(fold_metrics)
    summary = {"label": label_name, "model": model_name}
    metric_cols = ["accuracy", "balanced_accuracy", "precision_macro", "recall_macro", "f1_macro", "auc_macro"]
    for metric in metric_cols:
        summary[f"{metric}_mean"] = float(df[metric].mean())
        summary[f"{metric}_std"] = float(df[metric].std(ddof=0))
    return summary


def _save_structured_outputs(output_dir, label_name, model_name, fold_metrics, best_params):
    """Save fold metrics, summary metrics, and best params."""
    output_dir.mkdir(parents=True, exist_ok=True)
    fold_df = pd.DataFrame(fold_metrics)
    fold_df.insert(0, "model", model_name)
    fold_df.insert(0, "label", label_name)
    summary_df = pd.DataFrame([_fold_metrics_to_summary(fold_metrics, label_name, model_name)])

    fold_metrics_path = output_dir / "fold_metrics.csv"
    metrics_summary_path = output_dir / "metrics_summary.csv"
    best_params_path = output_dir / "best_params.json"
    fold_df.to_csv(fold_metrics_path, index=False)
    summary_df.to_csv(metrics_summary_path, index=False)
    with open(best_params_path, "w", encoding="utf-8") as f:
        json.dump(
            {"label": label_name, "model": model_name, "sample_level": _effective_sample_level(), "best_params": best_params},
            f,
            indent=2,
            ensure_ascii=False,
        )
    logger.info(f"Saved structured outputs to {output_dir}")
    return fold_metrics_path, metrics_summary_path, best_params_path


if TORCH_AVAILABLE:
    class _TinyLSTMNet(nn.Module):
        def __init__(self, input_dim, hidden_size=16, dropout=0.2, num_classes=2):
            super().__init__()
            self.lstm = nn.LSTM(input_size=input_dim, hidden_size=hidden_size, batch_first=True)
            self.dropout = nn.Dropout(dropout)
            self.fc = nn.Linear(hidden_size, num_classes)

        def forward(self, x):
            # x: [B, T, F]
            out, _ = self.lstm(x)
            h = out[:, -1, :]
            h = self.dropout(h)
            return self.fc(h)


    class LightweightLSTMClassifier:
        """A small PyTorch LSTM wrapper with sklearn-like API."""
        def __init__(
            self,
            hidden_size=16,
            dropout=0.2,
            lr=1e-3,
            weight_decay=1e-5,
            epochs=40,
            batch_size=16,
            patience=6,
            random_state=42,
        ):
            self.hidden_size = hidden_size
            self.dropout = dropout
            self.lr = lr
            self.weight_decay = weight_decay
            self.epochs = epochs
            self.batch_size = batch_size
            self.patience = patience
            self.random_state = random_state
            self.model = None
            self.classes_ = None

        def _set_seed(self):
            random.seed(self.random_state)
            np.random.seed(self.random_state)
            torch.manual_seed(self.random_state)

        def fit(self, X, y):
            self._set_seed()
            X = np.asarray(X, dtype=np.float32)
            y = np.asarray(y, dtype=np.int64)
            if X.ndim == 2:
                X = X[:, None, :]
            self.classes_ = np.unique(y)
            n_classes = int(max(len(self.classes_), 2))
            input_dim = X.shape[-1]
            self.model = _TinyLSTMNet(
                input_dim=input_dim,
                hidden_size=self.hidden_size,
                dropout=self.dropout,
                num_classes=n_classes,
            )
            criterion = nn.CrossEntropyLoss()
            optimizer = optim.Adam(
                self.model.parameters(),
                lr=self.lr,
                weight_decay=self.weight_decay,
            )

            dataset = torch.utils.data.TensorDataset(
                torch.from_numpy(X),
                torch.from_numpy(y),
            )
            loader = torch.utils.data.DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

            best_loss = float("inf")
            best_state = None
            epochs_no_improve = 0

            self.model.train()
            for _ in range(self.epochs):
                epoch_loss = 0.0
                for xb, yb in loader:
                    optimizer.zero_grad()
                    logits = self.model(xb)
                    loss = criterion(logits, yb)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 3.0)
                    optimizer.step()
                    epoch_loss += float(loss.item())
                avg_loss = epoch_loss / max(len(loader), 1)
                if avg_loss < best_loss - 1e-6:
                    best_loss = avg_loss
                    best_state = copy.deepcopy(self.model.state_dict())
                    epochs_no_improve = 0
                else:
                    epochs_no_improve += 1
                    if epochs_no_improve >= self.patience:
                        break

            if best_state is not None:
                self.model.load_state_dict(best_state)
            self.model.eval()
            return self

        def predict_proba(self, X):
            X = np.asarray(X, dtype=np.float32)
            if X.ndim == 2:
                X = X[:, None, :]
            with torch.no_grad():
                logits = self.model(torch.from_numpy(X))
                probs = torch.softmax(logits, dim=1).cpu().numpy()
            return probs

        def predict(self, X):
            probs = self.predict_proba(X)
            return np.argmax(probs, axis=1)
else:
    class LightweightLSTMClassifier:
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is not installed in current environment")


def _build_model(model_name, param):
    if model_name == "mlp":
        hidden_layer_sizes = param.get("hidden_layer_sizes", (32,))
        alpha = param.get("alpha", 1e-3)
        learning_rate_init = param.get("learning_rate_init", 1e-3)
        max_iter = param.get("max_iter", 1000)
        return MLPClassifier(
            hidden_layer_sizes=hidden_layer_sizes,
            alpha=alpha,
            learning_rate_init=learning_rate_init,
            max_iter=max_iter,
            random_state=config.seed,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=25,
            tol=1e-4,
        )
    if model_name == "lightgbm":
        if not LIGHTGBM_AVAILABLE:
            raise ImportError("lightgbm is not installed in current environment")
        return LGBMClassifier(
            n_estimators=param.get("n_estimators", 120),
            learning_rate=param.get("learning_rate", 0.05),
            num_leaves=param.get("num_leaves", 31),
            subsample=param.get("subsample", 0.9),
            colsample_bytree=param.get("colsample_bytree", 0.9),
            objective="multiclass" if config.class_num > 2 else "binary",
            random_state=config.seed,
            n_jobs=-1,
            verbosity=-1,
        )
    if model_name == "lstm":
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch is not installed in current environment")
        return LightweightLSTMClassifier(
            hidden_size=param.get("hidden_size", 16),
            dropout=param.get("dropout", 0.2),
            lr=param.get("lr", 1e-3),
            weight_decay=param.get("weight_decay", 1e-5),
            epochs=param.get("epochs", 40),
            batch_size=param.get("batch_size", 16),
            patience=param.get("patience", 6),
            random_state=config.seed,
        )
    raise ValueError(f"Unsupported model_name: {model_name}")


def _get_param_grid(model_name):
    if model_name == "mlp":
        return [
            {"hidden_layer_sizes": (16,), "alpha": 1e-3, "learning_rate_init": 1e-3, "max_iter": 800},
            {"hidden_layer_sizes": (32,), "alpha": 1e-3, "learning_rate_init": 1e-3, "max_iter": 1000},
            {"hidden_layer_sizes": (64,), "alpha": 1e-2, "learning_rate_init": 5e-4, "max_iter": 1200},
        ]
    if model_name == "lightgbm":
        return [
            {"n_estimators": 80, "learning_rate": 0.05, "num_leaves": 15, "subsample": 0.9, "colsample_bytree": 0.9},
            {"n_estimators": 120, "learning_rate": 0.05, "num_leaves": 31, "subsample": 0.9, "colsample_bytree": 0.9},
            {"n_estimators": 160, "learning_rate": 0.03, "num_leaves": 31, "subsample": 0.85, "colsample_bytree": 0.85},
        ]
    if model_name == "lstm":
        return [
            {"hidden_size": 16, "dropout": 0.2, "lr": 1e-3, "weight_decay": 1e-5, "epochs": 40, "batch_size": 16, "patience": 6},
            {"hidden_size": 32, "dropout": 0.3, "lr": 8e-4, "weight_decay": 1e-5, "epochs": 50, "batch_size": 16, "patience": 7},
            {"hidden_size": 48, "dropout": 0.3, "lr": 5e-4, "weight_decay": 5e-5, "epochs": 60, "batch_size": 16, "patience": 8},
        ]
    raise ValueError(f"Unsupported model_name: {model_name}")


def _get_ovr_scores(model, X):
    if hasattr(model, "predict_proba"):
        score = model.predict_proba(X)
    elif hasattr(model, "decision_function"):
        score = model.decision_function(X)
    else:
        pred = model.predict(X)
        classes = np.unique(pred)
        score = np.zeros((len(pred), max(len(classes), 2)))
        for i, p in enumerate(pred):
            score[i, int(p)] = 1.0
    score = np.asarray(score)
    if score.ndim == 1:
        score = np.vstack([-score, score]).T
    return score


def _suggest_params_optuna(trial, model_name):
    if model_name == "mlp":
        return {
            "hidden_layer_sizes": (trial.suggest_categorical("hidden_size", [16, 32, 64]),),
            "alpha": trial.suggest_float("alpha", 1e-5, 1e-2, log=True),
            "learning_rate_init": trial.suggest_float("learning_rate_init", 1e-4, 5e-3, log=True),
            "max_iter": trial.suggest_int("max_iter", 600, 1500),
        }
    if model_name == "lightgbm":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 60, 220),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 7, 63),
            "subsample": trial.suggest_float("subsample", 0.7, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0),
        }
    if model_name == "lstm":
        return {
            "hidden_size": trial.suggest_categorical("hidden_size", [8, 16, 32, 48]),
            "dropout": trial.suggest_float("dropout", 0.1, 0.5),
            "lr": trial.suggest_float("lr", 1e-4, 5e-3, log=True),
            "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True),
            "epochs": trial.suggest_int("epochs", 30, 70),
            "batch_size": trial.suggest_categorical("batch_size", [8, 16, 32]),
            "patience": trial.suggest_int("patience", 4, 10),
        }
    raise ValueError(f"Unsupported model for optuna: {model_name}")


def _optuna_search_params(feature_folds, label_folds, n_folds, i_test, model_name, n_trials):
    if not OPTUNA_AVAILABLE:
        raise ImportError("Optuna is not installed but --use-optuna was requested")
    if model_name == "lstm" and not TORCH_AVAILABLE:
        raise ImportError("PyTorch is not installed but lstm baseline was requested")

    def objective(trial):
        params = _suggest_params_optuna(trial, model_name)
        fold_scores = []
        for j_dev in range(n_folds):
            if i_test == j_dev:
                continue
            train_X, dev_X, _, train_y, dev_y, _ = get_train_dev_test_splits(
                n_folds, i_test, j_dev, feature_folds, label_folds
            )
            if len(train_X) == 0 or len(dev_X) == 0:
                continue

            train_X = np.nan_to_num(train_X.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
            dev_X = np.nan_to_num(dev_X.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
            train_y = np.nan_to_num(train_y.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0).astype(int)
            dev_y = np.nan_to_num(dev_y.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0).astype(int)

            if model_name in ("mlp", "lstm"):
                scaler = MinMaxScaler()
                train_X = scaler.fit_transform(train_X)
                dev_X = scaler.transform(dev_X)

            model = _build_model(model_name, params)
            model.fit(train_X, train_y)
            score = f1_score(dev_y, model.predict(dev_X), average="macro", zero_division=0)
            fold_scores.append(score)

        if not fold_scores:
            return 0.0
        return float(np.mean(fold_scores))

    sampler = optuna.samplers.TPESampler(seed=config.seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    best = dict(study.best_params)
    if model_name == "mlp" and "hidden_size" in best:
        best["hidden_layer_sizes"] = (best.pop("hidden_size"),)
    return best


def compare_hyperparameters(train_features, train_labels, dev_features, dev_labels, c_params, n_features): 
    # array that collect the scores for each param and each number of features
    eval_scores_all_params = np.zeros([len(c_params), n_features, 4])
    
    # Clean features and labels to remove any NaN or infinite values
    train_features = np.nan_to_num(train_features.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    train_labels = np.nan_to_num(train_labels.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    dev_features = np.nan_to_num(dev_features.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    dev_labels = np.nan_to_num(dev_labels.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    
    # for each parameter and each number of feature train a classifier
    for param in c_params:
        for feature in range(n_features, 0, -1):
            rfe = rfe_model(train_features, train_labels, param, feature)
            # evaluate the classifier on the dev set
            scores_per_feature = evaluate(rfe, dev_features, dev_labels)
            # include the scores in the score array
            eval_scores_all_params[c_params.index(param), feature-1] += scores_per_feature
        
    return np.array(eval_scores_all_params)
def nested_cv_rfe(feature_folds, label_folds, n_folds, c_params, n_features):
    # array to collect the scores during training
    scores = np.zeros([n_folds, len(c_params), n_features, 4])
    scores_per_feature = np.zeros([n_folds, n_features, 4])
    # lists to collect the best params and the best number of features per fold and the final evaluations per fold
    best_params = []
    best_n_features = []
    CV_eval = []

    # set index for test set
    for i_test in range(n_folds):
        dev_folds_to_use = [j for j in range(n_folds) if j != i_test]
        if args.fast_svm_rfe and len(dev_folds_to_use) > 3:
            dev_folds_to_use = dev_folds_to_use[::2]
        logger.info(
            f"[legacy-rfe] Starting outer fold {i_test + 1}/{n_folds} "
            f"(inner dev folds={len(dev_folds_to_use)}, C candidates={len(c_params)}, "
            f"selected-feature candidates={n_features})"
        )
        # set index for dev set
        for j_dev in dev_folds_to_use:
            # try each combination of test and dev sets
            logger.info(
                f"[legacy-rfe] Outer fold {i_test + 1}/{n_folds}: "
                f"evaluating dev fold {j_dev + 1}/{n_folds}"
            )
            train_features, dev_features, test_features, train_labels, dev_labels, test_labels = get_train_dev_test_splits(
                n_folds, i_test, j_dev, feature_folds, label_folds)
            
            # 妫€鏌ユ暟鎹泦鏄惁涓虹┖
            if len(train_features) == 0 or len(dev_features) == 0 or len(test_features) == 0:
                continue

            scaler = MinMaxScaler()
            train_features = scaler.fit_transform(train_features)
            dev_features = scaler.transform(dev_features)
            # compare the hyperparameters on each test - dev combination
            scores[i_test] += compare_hyperparameters(train_features, train_labels, dev_features, dev_labels,
                                                      c_params, n_features)

        # calculate the mean of evaluations for each parameter over all n_folds-1 dev sets
        if len(dev_folds_to_use) > 0:
            scores[i_test] /= len(dev_folds_to_use)

         # for each fold, extract the index of the best parameter and best number of features regarding f1-score
        f1 = scores[i_test, :, :, 3]
        # returns a tuple with indices (row, column) for the max value: row corresponds to param, column to n_features
        indices = np.unravel_index(np.argmax(f1), f1.shape)
        # retrieve best parameter from list via its index
        best_param = c_params[indices[0]]
        best_params.append(best_param)
        # retrieve best number of features by adding 1 to its index (since index starts at 0)
        best_n_feature = indices[1] + 1
        best_n_features.append(best_n_feature)
        logger.info(
            f"[legacy-rfe] Outer fold {i_test + 1}/{n_folds}: "
            f"best C={best_param}, best_n_features={best_n_feature}"
        )

        # train RFE model using best hyperparameter from inner cross-validation, on 90% train data (no dev set)
        train_features_fold, dev_features_fold, test_features_fold, train_labels_fold, dev_labels_fold, test_labels_fold = get_train_dev_test_splits(
            n_folds, i_test, i_test, feature_folds, label_folds)
        
        # 妫€鏌ユ暟鎹泦鏄惁涓虹┖
        if len(train_features_fold) == 0 or len(test_features_fold) == 0:
            continue

        scaler = MinMaxScaler()
        train_features_fold = scaler.fit_transform(train_features_fold)
        test_features_fold = scaler.transform(test_features_fold)

        final_model = rfe_model(train_features_fold, train_labels_fold, best_param, best_n_feature)
        test_scores = evaluate(final_model, test_features_fold, test_labels_fold)

        # 浣跨敤OneVsRestClassifier澶勭悊澶氬垎绫婚棶锟?
        ovr_classifier = OneVsRestClassifier(final_model)
        ovr_classifier.fit(train_features_fold, train_labels_fold)
        y_score = ovr_classifier.decision_function(test_features_fold)

        # 灏嗘爣绛句簩鍊煎寲
        test_labels_binarized = label_binarize(test_labels_fold, classes=ovr_classifier.classes_)

        # 涓烘瘡涓被鍒瓨鍌ㄥ綋鍓嶆姌鍙犵殑ROC鏁版嵁
        fold_tprs = []
        fold_aucs = []
        
        # 璁＄畻姣忎釜绫荤殑ROC鏇茬嚎鍜孉UC
        for i in range(len(ovr_classifier.classes_)):
            # 妫€鏌ョ储寮曟槸鍚﹀湪鏈夋晥鑼冨洿锟?
            if i >= test_labels_binarized.shape[1]:
                logger.warning(f"绫诲埆绱㈠紩 {i} 瓒呭嚭鑼冨洿锛岃烦杩嘡OC璁＄畻")
                continue
                
            # 妫€鏌ュ綋鍓嶇被鍒槸鍚︽湁姝ｆ牱鏈拰璐熸牱锟?
            current_class_labels = test_labels_binarized[:, i]
            
            # 妫€鏌ユ槸鍚︽湁姝ｆ牱鏈拰璐熸牱锟?
            if np.sum(current_class_labels) == 0:
                logger.warning(f"绫诲埆 {i} 娌℃湁姝ｆ牱鏈紝璺宠繃ROC璁＄畻")
                continue
            if np.sum(current_class_labels) == len(current_class_labels):
                logger.warning(f"绫诲埆 {i} 娌℃湁璐熸牱鏈紝璺宠繃ROC璁＄畻")
                continue
            
            # 澶勭悊浜屽垎绫绘儏鍐碉細y_score鍙兘鏄竴缁存暟锟?
            if y_score.ndim == 1:
                # 浜屽垎绫伙細鍙湁涓€涓被鐨勫垎锟?
                if i == 0:
                    fpr, tpr, _ = roc_curve(test_labels_binarized[:, i], y_score)
                    roc_auc = auc(fpr, tpr)
                    mean_fpr = np.linspace(0, 1, 100)
                    interp_tpr = np.interp(mean_fpr, fpr, tpr)
                    interp_tpr[0] = 0.0
                    fold_tprs.append(interp_tpr)
                    fold_aucs.append(roc_auc)
            else:
                # 澶氬垎绫伙細姣忎釜绫婚兘鏈夊垎锟?
                # 妫€鏌_score鐨勫垪鏁版槸鍚﹁冻锟?
                if i < y_score.shape[1]:
                    fpr, tpr, _ = roc_curve(test_labels_binarized[:, i], y_score[:, i])
                    roc_auc = auc(fpr, tpr)
                    mean_fpr = np.linspace(0, 1, 100)
                    interp_tpr = np.interp(mean_fpr, fpr, tpr)
                    interp_tpr[0] = 0.0
                    fold_tprs.append(interp_tpr)
                    fold_aucs.append(roc_auc)
                else:
                    logger.warning(f"绫诲埆 {i} 鐨勫垎鏁版暟缁勭储寮曡秴鍑鸿寖鍥达紝璺宠繃ROC璁＄畻")
        
        # 瀛樺偍褰撳墠鎶樺彔鐨勬墍鏈夌被鍒暟锟?
        # 鍒濆锟?tprs 锟?aucs 鍒楄〃锛堣嫢灏氭湭瀹氫箟锟?
        if 'tprs' not in locals():
            tprs = []
        if 'aucs' not in locals():
            aucs = []
        tprs.append(fold_tprs)
        aucs.append(fold_aucs)

        # append the best scores per fold to the final evaluation list
        CV_eval += [test_scores]
        logger.info(
            f"[legacy-rfe] Finished outer fold {i_test + 1}/{n_folds} "
            f"with test scores={test_scores}"
        )

    # calcualte the mean evaluation scores over all n_folds
    final_scores_mean = np.mean(CV_eval, axis=0)
    final_scores_std = np.std(CV_eval, axis=0)
    logger.info(f"final scores mean: {final_scores_mean}")
    logger.info(f"final scores sd: {final_scores_std}")
    logger.info(f"Fold {i_test + 1} evaluation scores: {test_scores}")
    logger.info(f"Current CV_eval: {CV_eval}")
    
    # 閲嶆柊缁勭粐ROC鏁版嵁锛氭寜绫诲埆鑰屼笉鏄寜鎶樺彔
    class_tprs = []
    class_aucs = []
    
    # 纭畾鏈€澶х被鍒暟閲忥紙涓嶅悓fold鍙兘鏈変笉鍚屾暟閲忕殑鏈夋晥绫诲埆锟?
    max_classes = max(len(fold_tprs) for fold_tprs in tprs) if tprs else 0
    
    for class_idx in range(max_classes):
        class_fold_tprs = []
        class_fold_aucs = []
        
        for fold_idx in range(len(tprs)):
            # 妫€鏌ュ綋鍓峟old鏄惁鏈夎繖涓被鍒殑鏁版嵁
            if class_idx < len(tprs[fold_idx]):
                class_fold_tprs.append(tprs[fold_idx][class_idx])
                class_fold_aucs.append(aucs[fold_idx][class_idx])
            else:
                # 濡傛灉褰撳墠fold娌℃湁杩欎釜绫诲埆鐨勬暟鎹紝璺宠繃
                logger.warning(f"Fold {fold_idx} has no ROC data for class {class_idx}, skipping")
        
        # 鍙湁褰撴湁鑷冲皯涓€涓猣old鏈夎繖涓被鍒殑鏁版嵁鏃舵墠娣诲姞
        if class_fold_tprs:
            class_tprs.append(class_fold_tprs)
            class_aucs.append(class_fold_aucs)
        else:
            logger.warning(f"No fold has valid ROC data for class {class_idx}")
    
    logger.info(f"Reorganized ROC data: {len(class_tprs)} classes, folds per class: {[len(x) for x in class_tprs]}")
    
    return final_scores_mean, final_scores_std, best_params, best_n_features, CV_eval, class_tprs, class_aucs


def nested_cv_standard(feature_folds, label_folds, n_folds, model_name, param_grid, use_optuna=False, optuna_trials=20):
    best_params = []
    CV_eval = []
    tprs = []
    aucs = []
    mean_fpr = np.linspace(0, 1, 100)

    for i_test in range(n_folds):
        if use_optuna and model_name in ("mlp", "lightgbm", "lstm"):
            best_param = _optuna_search_params(
                feature_folds, label_folds, n_folds, i_test, model_name, optuna_trials
            )
            logger.info(f"[Optuna] fold={i_test} best params for {model_name}: {best_param}")
        else:
            inner_scores = np.zeros((len(param_grid), 4), dtype=float)
            inner_counts = np.zeros(len(param_grid), dtype=float)

            for j_dev in range(n_folds):
                if i_test == j_dev:
                    continue
                train_X, dev_X, test_X_unused, train_y, dev_y, test_y_unused = get_train_dev_test_splits(
                    n_folds, i_test, j_dev, feature_folds, label_folds
                )
                if len(train_X) == 0 or len(dev_X) == 0:
                    continue

                train_X = np.nan_to_num(train_X.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
                dev_X = np.nan_to_num(dev_X.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
                train_y = np.nan_to_num(train_y.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0).astype(int)
                dev_y = np.nan_to_num(dev_y.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0).astype(int)

                if model_name in ("mlp", "lstm"):
                    scaler = MinMaxScaler()
                    train_X = scaler.fit_transform(train_X)
                    dev_X = scaler.transform(dev_X)

                for p_idx, param in enumerate(param_grid):
                    model = _build_model(model_name, param)
                    model.fit(train_X, train_y)
                    inner_scores[p_idx] += np.array(evaluate(model, dev_X, dev_y))
                    inner_counts[p_idx] += 1

            valid_param_idx = np.where(inner_counts > 0)[0]
            if len(valid_param_idx) == 0:
                continue

            avg_scores = np.zeros_like(inner_scores)
            avg_scores[valid_param_idx] = inner_scores[valid_param_idx] / inner_counts[valid_param_idx].reshape(-1, 1)
            best_idx = int(np.argmax(avg_scores[:, 3]))
            best_param = param_grid[best_idx]
        best_params.append(best_param)

        train_X, dev_X_unused, test_X, train_y, dev_y_unused, test_y = get_train_dev_test_splits(
            n_folds, i_test, i_test, feature_folds, label_folds
        )
        if len(train_X) == 0 or len(test_X) == 0:
            continue

        train_X = np.nan_to_num(train_X.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        test_X = np.nan_to_num(test_X.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        train_y = np.nan_to_num(train_y.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0).astype(int)
        test_y = np.nan_to_num(test_y.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0).astype(int)

        if model_name in ("mlp", "lstm"):
            scaler = MinMaxScaler()
            train_X = scaler.fit_transform(train_X)
            test_X = scaler.transform(test_X)

        final_model = _build_model(model_name, best_param)
        final_model.fit(train_X, train_y)
        test_scores = evaluate(final_model, test_X, test_y)
        CV_eval.append(test_scores)

        y_score = _get_ovr_scores(final_model, test_X)
        classes = np.unique(train_y)
        test_y_binarized = label_binarize(test_y, classes=classes)
        if test_y_binarized.ndim == 1:
            test_y_binarized = np.vstack([1 - test_y_binarized, test_y_binarized]).T

        fold_tprs = []
        fold_aucs = []
        n_classes_score = y_score.shape[1]
        n_classes_true = test_y_binarized.shape[1]
        n_loop = min(n_classes_score, n_classes_true)
        for i_class in range(n_loop):
            class_labels = test_y_binarized[:, i_class]
            if np.sum(class_labels) == 0 or np.sum(class_labels) == len(class_labels):
                continue
            fpr, tpr, _ = roc_curve(class_labels, y_score[:, i_class])
            roc_auc = auc(fpr, tpr)
            interp_tpr = np.interp(mean_fpr, fpr, tpr)
            interp_tpr[0] = 0.0
            fold_tprs.append(interp_tpr)
            fold_aucs.append(roc_auc)

        tprs.append(fold_tprs)
        aucs.append(fold_aucs)

    final_scores_mean = np.mean(CV_eval, axis=0) if CV_eval else np.array([0.0, 0.0, 0.0, 0.0])
    final_scores_std = np.std(CV_eval, axis=0) if CV_eval else np.array([0.0, 0.0, 0.0, 0.0])

    class_tprs = []
    class_aucs = []
    max_classes = max((len(x) for x in tprs), default=0)
    for class_idx in range(max_classes):
        c_tprs = []
        c_aucs = []
        for fold_idx in range(len(tprs)):
            if class_idx < len(tprs[fold_idx]):
                c_tprs.append(tprs[fold_idx][class_idx])
                c_aucs.append(aucs[fold_idx][class_idx])
        if c_tprs:
            class_tprs.append(c_tprs)
            class_aucs.append(c_aucs)

    return final_scores_mean, final_scores_std, best_params, None, CV_eval, class_tprs, class_aucs
def load_project_data():
    """浣跨敤椤圭洰鐨勯澶勭悊绠￠亾鍔犺浇鏁版嵁"""
    if config.L1:
        usecols = config.features + config.sti_features + [config.label, config.rawlabel]
        l1_path = _pick_existing_path([DATA_ROOT / "L1" / "eyetracking.xlsx"])
        rawdata = pd.read_excel(l1_path, sheet_name="eyetracking", usecols=usecols)
    elif config.L2:
        usecols = config.features + config.sti_features + [config.rawlabel]
        l2_path = _pick_existing_path([DATA_ROOT / "L2" / "L2_Adult_eyetracking_split.xlsx"])
        rawdata = pd.read_excel(l2_path, sheet_name="Sheet1", usecols=usecols)
    else:
        usecols = config.features + config.sti_features + [config.label, config.rawlabel]
        mix_path = _pick_existing_path([DATA_ROOT / "L2" / "L2_Adult_eyetracking_split.xlsx"])
        rawdata1 = pd.read_excel(mix_path, sheet_name="eyetracking", usecols=usecols)
        rawdata2 = pd.read_excel(mix_path, sheet_name="Sheet1", usecols=usecols)
        # 鍚堝苟涓や釜鏁版嵁鏂囦欢
        rawdata = pd.concat([rawdata1, rawdata2], ignore_index=True)
    
    rawdata = rawdata.dropna(subset=[config.rawlabel])
    
    # 鏍规嵁閰嶇疆閫夋嫨鐗瑰緛
    if config.L1 and config.demo:
        features = config.features + config.sti_features + config.L1plusdemo
    elif config.L2 and config.LHQ:
        features = config.features + config.sti_features + config.L2changelable
    else:
        features = config.features + config.sti_features
    
    # 娓呮礂鏁版嵁
    data = clean_data(rawdata, test=config.test)
    return data

def create_folds(data_df):
    """鍒涘缓涓庨」鐩竴鑷寸殑浜ゅ弶楠岃瘉鎶樺彔"""
    # 纭繚GROUP鍙橀噺寮曠敤姝ｇ‘鐨勬爣绛惧垪
    grouped = data_df.groupby(GROUP)
    subjects_by_group = {group: df[ID].unique() for group, df in grouped}
    
    n_folds = NUM_FOLDS
    folds = [[] for _ in range(n_folds)]

    logger.info(f"Number of unique groups: {len(subjects_by_group)}")
    for group, subjects in subjects_by_group.items():
        logger.info(f"Group {group}: {len(subjects)} subjects")

    # 瀵规瘡涓粍鐨勫彈璇曡€呰繘琛岄殢鏈烘墦涔卞苟鍒嗛厤鍒版姌鍙犱腑
    for group, subjects in subjects_by_group.items():
        random.shuffle(subjects)
        for i, subj in enumerate(subjects):
            folds[i % n_folds].append(subj)

    # 闅忔満鎵撲贡姣忎釜鎶樺彔涓殑鍙楄瘯鑰呴『锟?
    for fold in folds:
        random.shuffle(fold)
    
    return folds, subjects_by_group


def _parse_smash_runs(data_df: pd.DataFrame):
    available = sorted(
        pd.to_numeric(data_df["text_id"], errors="coerce").dropna().astype(int).unique().tolist()
    )
    if not args.smash_runs:
        return available

    requested = []
    for raw in args.smash_runs.split(","):
        raw = raw.strip()
        if not raw:
            continue
        requested.append(int(raw))

    missing = sorted(set(requested) - set(available))
    if missing:
        logger.warning(f"Requested smash text_id values not present after cleaning: {missing}")
    return [run for run in requested if run in available]


def _run_baseline_on_data(
    data_df: pd.DataFrame,
    label_name: str,
    model_name: str,
    output_dir: Path,
    text_tag=None,
):
    if text_tag is None:
        logger.info(f"Running pooled-text baseline for label={label_name}, model={model_name}")
    else:
        logger.info(
            f"Running filtered-text baseline for label={label_name}, model={model_name}, "
            f"texts={text_tag}, rows={len(data_df)}, subjects={data_df[ID].nunique()}"
        )

    folds, subjects_by_group = create_folds(data_df)
    preset_best_params = _load_preset_best_params(label_name, model_name, len(folds))
    for i, fold in enumerate(folds):
        logger.info(f"Fold {i + 1} has {len(fold)} subjects")
        logger.info(f"Subjects in Fold {i + 1}: {fold}")

    if model_name in ("ahn_cnn", "transformer_encoder", "cnn_gru", "cnn_rnn"):
        X_seq_list, X_global, y, subject_ids, sample_ids, lengths, seq_feature_names, global_feature_names = sequence_refactor.prepare_sentence_level_sequences(
            data_df, config, logger
        )
        logger.info(f"Sequence feature count={len(seq_feature_names)}, global feature count={len(global_feature_names)}")
        fold_metrics, best_params = sequence_refactor.nested_cv_sequence(
            X_seq_list=X_seq_list,
            X_global=X_global,
            y=y,
            subject_ids=subject_ids,
            folds=folds,
            config=config,
            logger=logger,
            param_grid=sequence_refactor.get_sequence_param_grid(model_name),
            model_name=model_name,
            preset_best_params=preset_best_params,
        )
    else:
        if _effective_sample_level() == "sentence":
            aggregate_df = common_refactor.prepare_sentence_level_aggregate(data_df, config, logger)
        else:
            aggregate_df = common_refactor.prepare_subject_level_aggregate(data_df, config, logger)
        X, y, subject_ids, sample_ids, feature_names = common_refactor.dataframe_to_sentence_vecs(aggregate_df)
        logger.info(f"Aggregate feature names used: {feature_names}")
        fold_metrics, best_params = tabular_refactor.nested_cv_tabular(
            X=X,
            y=y,
            subject_ids=subject_ids,
            folds=folds,
            model_name=model_name,
            param_grid=tabular_refactor.tabular_param_grid(model_name, X.shape[1]),
            config=config,
            logger=logger,
            rfe_step=args.rfe_step,
            preset_best_params=preset_best_params,
        )

    fold_metrics_path, metrics_summary_path, best_params_path = common_refactor.save_structured_outputs(
        output_dir=output_dir,
        label_name=label_name,
        model_name=model_name,
        fold_metrics=fold_metrics,
        best_params=best_params,
        sample_level=_effective_sample_level(),
        logger=logger,
    )
    logger.info(
        f"Finished label={label_name}, model={model_name}, texts={text_tag}. "
        f"Outputs: {fold_metrics_path}, {metrics_summary_path}, {best_params_path}"
    )

    summary = common_refactor.fold_metrics_to_summary(fold_metrics, label_name, model_name)
    summary["sample_level"] = _effective_sample_level()
    summary["text_id"] = "pooled" if text_tag is None else str(text_tag)
    summary["n_rows"] = int(len(data_df))
    summary["n_subjects"] = int(data_df[ID].nunique())
    return summary


def _run_joint_smash_baseline(data_df: pd.DataFrame, label_name: str, model_name: str, output_dir: Path):
    selected_text_ids = _parse_smash_runs(data_df)
    if not selected_text_ids:
        logger.warning(f"No valid smash text_id values were found for label={label_name}, model={model_name}")
        return

    text_mask = pd.to_numeric(data_df["text_id"], errors="coerce").isin(selected_text_ids)
    smash_df = data_df[text_mask].copy()
    if smash_df.empty:
        logger.warning(
            f"Filtered smash dataset is empty for label={label_name}, model={model_name}, "
            f"texts={selected_text_ids}"
        )
        return

    label_counts = smash_df.groupby(ID)[GROUP].first().value_counts().to_dict()
    if len(label_counts) < 2:
        logger.warning(
            f"Filtered smash dataset has only one subject-level class for label={label_name}, "
            f"model={model_name}, texts={selected_text_ids}: {label_counts}"
        )
        return

    text_tag = "joint:" + ",".join(str(text_id) for text_id in selected_text_ids)
    if args.smash_sequential:
        logger.info(
            f"Smash sequential mode: one shared model, fine-tuned over text_id in order {selected_text_ids} "
            f"for label={label_name}, model={model_name}"
        )

        folds, _ = create_folds(smash_df)
        preset_best_params = _load_preset_best_params(label_name, model_name, len(folds))

        if model_name not in ("ahn_cnn", "transformer_encoder", "cnn_gru", "cnn_rnn"):
            raise ValueError(
                f"--smash-sequential is only supported for torch-based sequence baselines; got model={model_name}."
            )

        X_seq_list, X_global, y, subject_ids, sample_ids, lengths, seq_feature_names, global_feature_names = sequence_refactor.prepare_sentence_level_sequences(
            smash_df, config, logger
        )
        logger.info(f"Sequence feature count={len(seq_feature_names)}, global feature count={len(global_feature_names)}")

        fold_metrics, best_params = sequence_refactor.nested_cv_sequence_text_sequential(
            X_seq_list=X_seq_list,
            X_global=X_global,
            y=y,
            subject_ids=subject_ids,
            sample_ids=sample_ids,
            folds=folds,
            config=config,
            logger=logger,
            param_grid=sequence_refactor.get_sequence_param_grid(model_name),
            model_name=model_name,
            text_id_order=selected_text_ids,
            preset_best_params=preset_best_params,
        )

        fold_metrics_path, metrics_summary_path, best_params_path = common_refactor.save_structured_outputs(
            output_dir=output_dir,
            label_name=label_name,
            model_name=model_name,
            fold_metrics=fold_metrics,
            best_params=best_params,
            sample_level=_effective_sample_level(),
            logger=logger,
        )
        logger.info(
            f"Finished label={label_name}, model={model_name}, texts={text_tag}. "
            f"Outputs: {fold_metrics_path}, {metrics_summary_path}, {best_params_path}"
        )
        return

    logger.info(
        f"Smash joint mode: combining text_id values {selected_text_ids} and training one shared "
        f"model for label={label_name}, model={model_name}"
    )
    _run_baseline_on_data(
        data_df=smash_df,
        label_name=label_name,
        model_name=model_name,
        output_dir=output_dir,
        text_tag=text_tag,
    )


def run_for_label(label_name: str, model_name: str):
    global GROUP, BATCH_SUBJECTS, SAMPLE_LEVEL
    config.label = label_name
    GROUP = label_name
    SAMPLE_LEVEL = args.sample_level
    BATCH_SUBJECTS = SAMPLE_LEVEL == "subject"
    if model_name == "lstm":
        logger.warning(
            "The old lstm baseline treats aggregate features as a length-1 sequence. "
            "Use --baseline-model ahn_cnn or transformer_encoder for real sentence-level eye-movement sequences."
        )

    data_df = load_project_data()
    label_tag = label_name.replace(" ", "_").replace("/", "_")

    if not args.smash:
        output_dir = OUTPUT_ROOT / model_name / _effective_sample_level() / label_tag
        _run_baseline_on_data(
            data_df=data_df,
            label_name=label_name,
            model_name=model_name,
            output_dir=output_dir,
            text_tag=None,
        )
        return

    smash_root = OUTPUT_ROOT / model_name / _effective_sample_level() / label_tag / "smash"
    _run_joint_smash_baseline(data_df, label_name, model_name, smash_root)


def main():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    logger.info(f"newBaseline output root: {OUTPUT_ROOT}")
    logger.info(f"sample level: {_effective_sample_level()}")

    if args.baseline_model == "all":
        models_to_run = ["svm", "mlp", "lightgbm", "ahn_cnn", "transformer_encoder"]
    else:
        models_to_run = [args.baseline_model]

    if "lightgbm" in models_to_run and not LIGHTGBM_AVAILABLE:
        logger.warning("lightgbm not installed; skipping lightgbm baseline.")
        models_to_run = [m for m in models_to_run if m != "lightgbm"]
    torch_models = ("lstm", "ahn_cnn", "transformer_encoder", "cnn_gru", "cnn_rnn")
    if any(m in models_to_run for m in torch_models) and not TORCH_AVAILABLE:
        logger.warning("torch not installed; skipping torch-based sequence baselines.")
        models_to_run = [m for m in models_to_run if m not in torch_models]

    if not models_to_run:
        logger.error("No baseline model available to run.")
        return 1

    if args.use_optuna and not OPTUNA_AVAILABLE:
        logger.warning("Optuna is not installed; falling back to predefined param grid.")

    if args.dataset == "L2" and not args.label:
        for label in LABELS_TO_RUN:
            for model_name in models_to_run:
                logger.info(f"Running baseline for label={label}, model={model_name}")
                run_for_label(label, model_name)
        return 0
    for model_name in models_to_run:
        logger.info(f"Running baseline for label={config.label}, model={model_name}")
        run_for_label(config.label, model_name)
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
