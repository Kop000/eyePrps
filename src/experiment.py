import random
import numpy as np
import torch
import data
import models
import roc
import copy
import argparse
import csv
import json
import logging
from logger_config import logger
from predict import PRE
import pandas as pd
from constants import Config
import os
import matplotlib.pyplot as plt
from lossVisualizer import TrainingVisualizer
from datetime import datetime
from sklearn import metrics as sk_metrics
from attention_analyzer import create_attention_analyzer
from shap_analyzer import create_shap_analyzer
from lstm_hidden_analyzer import create_lstm_hidden_analyzer
from Wandb import WandBLogger, create_wandb_config
from result_paths import build_run_output_path, get_run_name, get_run_output_dir


from correlation_analyzer import analyze_prediction_probability_correlations
try:
    import optuna
except ImportError:
    optuna = None

# 瀵煎叆鏂扮殑棰勬祴鍔熻兘
NEW_PREDICTION_FEATURES_AVAILABLE = False
get_both_level_predictions = None
get_sentence_predictions_from_data = None
try:
    from models import get_both_level_predictions
except ImportError as e:
    logger.warning(f"Dual-level prediction export disabled: cannot import get_both_level_predictions ({e})")

try:
    from models import get_sentence_predictions_from_data
except ImportError as e:
    logger.info(f"Optional helper get_sentence_predictions_from_data not available ({e})")

if get_both_level_predictions is not None:
    NEW_PREDICTION_FEATURES_AVAILABLE = True
    logger.info("Dual-level prediction export is enabled")

parser = argparse.ArgumentParser(description="Run Eyetracking Classification Experiments")
parser.add_argument("--model", dest="model", type=str, default="lstm", help="Specify the model type (e.g., cnn, lstm)")
parser.add_argument("--tunesets", type=int, default=10)
parser.add_argument("--tune", dest="tune", action="store_true")
parser.add_argument("--no-tune", dest="tune", action="store_false")
parser.add_argument("--optuna", dest="optuna", action="store_true", default=False, help="Use Optuna for inner-loop hyperparameter search")
parser.add_argument("--no-optuna", dest="optuna", action="store_false", help="Disable Optuna-based hyperparameter search")
parser.add_argument("--optuna-trials", dest="optuna_trials", type=int, default=20, help="Number of Optuna trials for inner-loop search")
parser.add_argument(
    "--optuna-dev-folds",
    dest="optuna_dev_folds",
    type=int,
    default=3,
    help="Number of inner dev folds to sample per Optuna trial; use 0 to evaluate all available dev folds.",
)
parser.add_argument("--wordvectors", type=str, default="none")
parser.add_argument("--pretrain", dest="pretrain", action="store_true")
parser.add_argument("--subjpred", dest="batch_subjects", action="store_true")
parser.add_argument("--textpred", dest="batch_subjects", action="store_false")
parser.add_argument("--save-errors", dest="save_errors", type=argparse.FileType("w"))
parser.add_argument("--seed", dest="seed", type=int, default=42)
parser.add_argument("--cuda", dest="cudaid", default=0)
parser.add_argument("--test", dest="TEST", action="store_true", default=False, help="test in small dataset")
parser.add_argument("--plot", dest="plot", action="store_true", default=True, help="plot or not")
parser.add_argument("--smash", dest="smash", action="store_true", default=False, help="run 5 stories together or not")
parser.add_argument("--label", dest="label", type=str, default="group1", help="Your elevate target")
parser.add_argument(
    "--l2-target",
    dest="l2_target",
    choices=["label_l2pro_relax", "label_gsrt_median"],
    default="label_l2pro_relax",
    help=(
        "L2 subject-level classification target. label_gsrt_median creates a binary "
        "target from Reading&voc(GSRT Quotient): below the subject-level median=0, "
        "at or above the median=1."
    ),
)
parser.add_argument("--test_num", dest="test_num", type=int, default=20, help="Number of test subjects")
parser.add_argument("--class-num", dest="class_num", type=int, default=2, help="Number of classes for classification")
parser.add_argument("--mission", dest="mission", type=str, default="classification", choices=["classification", "prediction"], help="Type of prediction task (classification or regression)")
parser.add_argument("--load-params", dest="load_params", type=str, default=None, help="Path to load tuned parameters from JSON file")
parser.add_argument("--attention", dest="attention", action="store_true", default=True, help="Enable attention mechanism (default: True)")
parser.add_argument("--noattention", dest="attention", action="store_false", help="Disable attention mechanism")
parser.add_argument("--shap", dest="shap", action="store_true", default=True, help="Enable SHAP analysis (default: True)")
parser.add_argument("--no-shap", dest="shap", action="store_false", help="Disable SHAP analysis")
parser.add_argument("--hidden-state", dest="hidden_state", action="store_true", default=True, help="Enable LSTM hidden state analysis (default: True)")
parser.add_argument("--no-hidden-state", dest="hidden_state", action="store_false", help="Disable LSTM hidden state analysis")
parser.add_argument("--wandb", dest="wandb", action="store_true", default=True, help="Enable WandB logging (default: True)")
parser.add_argument("--no-wandb", dest="wandb", action="store_false", help="Disable WandB logging")
parser.add_argument("--shap-max-samples", dest="shap_max_samples", type=int, default=256, help="Maximum number of samples to explain per SHAP run")
parser.add_argument("--num-folds", dest="num_folds", type=int, default=8, help="Number of outer cross-validation folds")
parser.add_argument(
    "--feature-preset",
    dest="feature_preset",
    choices=["default", "sentence", "all"],
    default="default",
    help="Explicit feature preset for validation runs. Use 'sentence' for sentence-level eye-movement features, or 'all' for combined word-level and sentence-level eye-movement features.",
)
parser.add_argument("--summary-tag", dest="summary_tag", type=str, default="", help="Short experiment tag written to experiment_summary files")
parser.add_argument("--cv-repeats", dest="cv_repeats", type=int, default=5, help="Number of repeated CV rounds for sentence_sequence_lstm")
parser.add_argument("--cv-seeds", dest="cv_seeds", type=str, default="42,43,44,45,46", help="Comma-separated CV seeds for sentence_sequence_lstm")
parser.add_argument("--max-epochs", dest="max_epochs", type=int, default=50, help="Maximum epochs for sentence_sequence_lstm")
parser.add_argument("--smoke-test", dest="smoke_test", action="store_true", default=False, help="Run sentence_sequence_lstm smoke test only")
parser.add_argument("--sequence-lstm-tune", dest="sequence_lstm_tune", action="store_true", default=False, help="Tune sentence_sequence_lstm hyperparameters on the validation fold")
parser.add_argument("--sequence-lstm-grid", dest="sequence_lstm_grid", choices=["compact", "expanded", "wide"], default="compact", help="Hyperparameter grid for --sequence-lstm-tune")
parser.add_argument("--sequence-lstm-objective", dest="sequence_lstm_objective", choices=["auc", "balanced_accuracy", "macro_f1"], default="auc", help="Validation objective used for sentence_sequence_lstm hyperparameter selection")
parser.add_argument("--sequence-lstm-threshold", dest="sequence_lstm_threshold", choices=["fixed", "val-balanced"], default="fixed", help="Decision threshold policy for sentence_sequence_lstm")
parser.add_argument("--sequence-lstm-bidirectional", dest="sequence_lstm_bidirectional", action="store_true", default=False, help="Run sentence_sequence_lstm with a bidirectional LSTM encoder for exploratory performance comparison")
parser.add_argument("--sequence-lstm-attention", dest="sequence_lstm_attention", action="store_true", default=False, help="Add self-attention after the sentence_sequence_lstm encoder")
parser.add_argument("--sequence-lstm-class-weighted-loss", dest="sequence_lstm_class_weighted_loss", action="store_true", default=False, help="Use train-fold class-weighted cross-entropy for sentence_sequence_lstm")
parser.add_argument("--sequence-lstm-checkpoint-metric", dest="sequence_lstm_checkpoint_metric", choices=["val_loss", "auc", "balanced_accuracy", "macro_f1"], default="val_loss", help="Validation metric used to save the best sentence_sequence_lstm checkpoint")
parser.add_argument("--sequence-lstm-legacy-rng", dest="sequence_lstm_legacy_rng", action="store_true", default=False, help="Use the original sentence_sequence_lstm RNG flow without per-candidate deterministic reseeding")
parser.add_argument("--sequence-lstm-ensemble-top-k", dest="sequence_lstm_ensemble_top_k", type=int, default=1, help="Average predictions from the top-k validation-selected sentence_sequence_lstm candidates within each repeat x fold")
parser.add_argument(
    "--shuffle-seq-control",
    dest="shuffle_seq_control",
    action="store_true",
    default=False,
    help="Control experiment: shuffle token time-order within each sentence sequence",
)
parser.add_argument(
    "--no-shuffle-seq-control",
    dest="shuffle_seq_control",
    action="store_false",
    help="Disable sequence shuffle control",
)
parser.add_argument(
    "--shuffle-word-order-control",
    dest="shuffle_word_order_control",
    action="store_true",
    default=False,
    help="Control experiment: shuffle word/time-step order within each sentence",
)
parser.add_argument(
    "--no-shuffle-word-order-control",
    dest="shuffle_word_order_control",
    action="store_false",
    help="Disable within-sentence word-order shuffle control",
)
parser.add_argument(
    "--shuffle-subject-sentences-control",
    dest="shuffle_subject_sentences_control",
    action="store_true",
    default=False,
    help="Control experiment: shuffle sentence order within each subject batch",
)
parser.add_argument(
    "--no-shuffle-subject-sentences-control",
    dest="shuffle_subject_sentences_control",
    action="store_false",
    help="Disable within-subject sentence-order shuffle control",
)
parser.set_defaults(tune=False)
parser.set_defaults(batch_subjects=True)
parser.set_defaults(shap=True)
parser.set_defaults(attention=True)
parser.set_defaults(hidden_state=False)
args = parser.parse_args()


def apply_feature_preset(config, preset):
    if preset == "default":
        return
    if preset == "all":
        config.feature_level = "word"
        config.sti_features = ["subj", "text_id", "sn", "wn"]
        config.features = [
            "TRIAL_DWELL_TIME",
            "TRIAL_FIXATION_COUNT",
            "IA_RUN_COUNT",
            "IA_DWELL_TIME",
            "IA_FIRST_FIXATION_DURATION",
            "IA_FIRST_FIXATION_TIME",
            "IA_SECOND_FIXATION_DURATION",
            "IA_SECOND_FIXATION_TIME",
            "IA_REGRESSION_IN_COUNT",
            "IA_REGRESSION_OUT_COUNT",
            "IA_REGRESSION_PATH_DURATION",
            "Skip_Count",
            "Count_Regress_Out",
        ]
        config.L2changelable = []
        return
    if preset == "sentence":
        config.feature_level = "sentence"
        config.sti_features = ["subj", "text_id", "sn"]
        config.features = [
            "TRIAL_DWELL_TIME",
            "TRIAL_FIXATION_COUNT",
            "Skip_Count",
            "Count_Regress_Out",
        ]
        config.L2changelable = []
        return
    raise ValueError(f"Unknown feature preset: {preset}")


# 鍒濆鍖栧叏灞€閰嶇疆
config = Config()
config.feature_preset = args.feature_preset
apply_feature_preset(config, args.feature_preset)
config.model = args.model
config.tunesets = args.tunesets
config.tune = args.tune
config.optuna = args.optuna
config.optuna_trials = args.optuna_trials
config.optuna_dev_folds = args.optuna_dev_folds
config.wordvectors = args.wordvectors
config.pretrain = args.pretrain
config.batch_subjects = args.batch_subjects
config.save_errors = args.save_errors
config.seed = args.seed
config.cudaid = args.cudaid
config.test = args.TEST
config.plot = args.plot
config.smash = args.smash
config.label = args.label
config.langcol = args.l2_target
config.num_test_subjects = args.test_num
config.class_num = args.class_num
config.mission = args.mission
config.attention = args.attention
config.shap = args.shap
config.shap_max_samples = args.shap_max_samples
config.hidden_state = args.hidden_state
config.wandb = args.wandb
config.shuffle_seq_control = args.shuffle_seq_control
config.shuffle_word_order_control = args.shuffle_word_order_control
config.shuffle_subject_sentences_control = args.shuffle_subject_sentences_control

random.seed(config.seed)
np.random.seed(config.seed)
torch.manual_seed(config.seed)
if args.model == "cnn":
    MODEL_CLASS = models.CNNClassifier
elif args.model == "lstm":
    MODEL_CLASS = models.LSTMClassifier
elif args.model == "sentence_sequence_lstm":
    MODEL_CLASS = None
elif args.model == "lightllama":
    MODEL_CLASS = models.LightLLaMAClassifier
elif args.model.startswith("external_"):
    from external_model_wrapper import ExternalModelWrapper

    # Extract external model name (e.g., "external_beyelstm" -> "beyelstm")
    external_model_name = args.model.replace("external_", "")
    
    # Create a wrapper class that uses the external model name
    class ExternalModelWrapperClass:
        @classmethod
        def train_model(cls, *args, **kwargs):
            # Pass the external model name as a keyword argument
            return ExternalModelWrapper.train_model(*args, external_model_name=external_model_name, **kwargs)
    
    MODEL_CLASS = ExternalModelWrapperClass
else:
    raise ValueError(f"Unknown model type: {args.model}")

device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cuda":
    device = torch.device(f'cuda:{args.cudaid}')
# device = "cpu"

def getmeansd(dataset, batch: bool = False):
    if batch:
        tensors = [X for X, _, _ in dataset]
        tensors = torch.cat(tensors, axis=0)
        # remove padded tensors
        tensors = tensors[tensors.sum(dim=(1, 2)) != 0]
        means = torch.mean(tensors, dim=(0, 1))
        sd = torch.std(tensors, dim=(0, 1))
        return means, sd
    else:
        tensors = [X for X, _, _ in dataset]
        tensors = torch.cat(tensors, axis=0)
        # remove padded tensors
        tensors = tensors[tensors.sum(dim=1) != 0]
        means = torch.mean(tensors, 0)
        sd = torch.std(tensors, 0)
        return means, sd


def save_tuned_parameters(used_test_params, args, pred_level, run=None):
    """淇濆瓨璋冧紭鍚庣殑鍙傛暟"""
    output_dir = get_run_output_dir("parameters")
    os.makedirs(output_dir, exist_ok=True)
    
    run_suffix = f"_run{run}" if run is not None else ""
    params_filename = os.path.join(output_dir, f"tuned_params_{args.model}_{args.wordvectors}_{pred_level}{run_suffix}.json")
    
    with open(params_filename, "w") as f:
        json.dump(used_test_params, f, indent=2)
    
    logger.info(f"Tuned parameters saved to {params_filename}")
    return params_filename


def _format_metric(mean_value, std_value):
    if mean_value is None:
        return "NA"
    if std_value is None:
        return f"{float(mean_value):.6f}"
    return f"{float(mean_value):.6f} +/- {float(std_value):.6f}"


def _write_experiment_summary(summary_rows, args, config):
    if not summary_rows:
        return None, None

    summary_dir = get_run_output_dir("summary")
    csv_path = os.path.join(summary_dir, "experiment_summary.csv")
    txt_path = os.path.join(summary_dir, "experiment_summary.txt")
    fieldnames = [
        "summary_tag",
        "run_name",
        "model",
        "wordvectors",
        "prediction_level",
        "smash",
        "attention",
        "num_folds",
        "feature_preset",
        "feature_level",
        "shuffle_seq_control",
        "shuffle_word_order_control",
        "shuffle_subject_sentences_control",
        "row_type",
        "run",
        "auc_mean",
        "auc_std",
        "accuracy_mean",
        "accuracy_std",
        "balanced_accuracy_mean",
        "balanced_accuracy_std",
        "precision_macro_mean",
        "precision_macro_std",
        "macro_f1_mean",
        "macro_f1_std",
    ]

    context = {
        "summary_tag": args.summary_tag,
        "run_name": get_run_name(),
        "model": args.model,
        "wordvectors": args.wordvectors,
        "prediction_level": "subjectpred" if args.batch_subjects else "textpred",
        "smash": args.smash,
        "attention": args.attention,
        "num_folds": args.num_folds,
        "feature_preset": getattr(config, "feature_preset", "default"),
        "feature_level": config.feature_level,
        "shuffle_seq_control": args.shuffle_seq_control,
        "shuffle_word_order_control": args.shuffle_word_order_control,
        "shuffle_subject_sentences_control": args.shuffle_subject_sentences_control,
    }

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in summary_rows:
            merged = dict(context)
            merged.update(row)
            writer.writerow(merged)

    lines = [
        f"summary_tag: {args.summary_tag or 'NA'}",
        f"run_name: {get_run_name()}",
        f"model: {args.model}",
        f"wordvectors: {args.wordvectors}",
        f"prediction_level: {'subjectpred' if args.batch_subjects else 'textpred'}",
        f"smash: {args.smash}",
        f"attention: {args.attention}",
        f"num_folds: {args.num_folds}",
        f"feature_preset: {getattr(config, 'feature_preset', 'default')}",
        f"feature_level: {config.feature_level}",
        f"shuffle_seq_control: {args.shuffle_seq_control}",
        f"shuffle_word_order_control: {args.shuffle_word_order_control}",
        f"shuffle_subject_sentences_control: {args.shuffle_subject_sentences_control}",
        "",
    ]
    for row in summary_rows:
        lines.append(f"[{row.get('row_type', 'run')} run={row.get('run', 'NA')}]")
        lines.append(f"AUC: {_format_metric(row.get('auc_mean'), row.get('auc_std'))}")
        lines.append(f"Accuracy: {_format_metric(row.get('accuracy_mean'), row.get('accuracy_std'))}")
        lines.append(
            f"Balanced Accuracy: {_format_metric(row.get('balanced_accuracy_mean'), row.get('balanced_accuracy_std'))}"
        )
        lines.append(f"Macro F1: {_format_metric(row.get('macro_f1_mean'), row.get('macro_f1_std'))}")
        lines.append("")

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    return csv_path, txt_path


def load_tuned_parameters(filepath):
    """鍔犺浇璋冧紭鍚庣殑鍙傛暟"""
    try:
        with open(filepath, "r") as f:
            params = json.load(f)
        logger.info(f"Successfully loaded parameters from {filepath}")
        return params
    except Exception as e:
        logger.error(f"Failed to load parameters from {filepath}: {e}")
        return None


def get_params(paramdict) -> dict:
    selected_pars = dict()
    for k in paramdict:
        selected_pars[k] = random.sample(list(paramdict[k]), 1)[0]
    return selected_pars


def _safe_positive_probability(raw_scores):
    """Convert a 2-class score vector (probabilities or logits) to P(class=1)."""
    arr = np.asarray(raw_scores, dtype=float).reshape(-1)
    if arr.size == 0:
        return 0.0
    if arr.size == 1:
        return float(arr[0])
    if arr.size >= 2:
        if np.any(arr < 0) or np.any(arr > 1) or not np.isclose(arr.sum(), 1.0, atol=1e-3):
            logits = arr[:2]
            exp_logits = np.exp(logits - np.max(logits))
            probs = exp_logits / np.sum(exp_logits)
            return float(probs[1])
        return float(arr[1])
    return 0.0


def _compute_auc_score(y_true, y_pred_probs):
    y_true = np.asarray(y_true).reshape(-1)
    y_pred_probs = np.asarray(y_pred_probs, dtype=float)
    if y_pred_probs.ndim == 1:
        y_pred_probs = y_pred_probs.reshape(-1, 1)
    finite_mask = np.isfinite(y_true)
    if y_pred_probs.ndim == 2:
        finite_mask = finite_mask & np.all(np.isfinite(y_pred_probs), axis=1)
    else:
        finite_mask = finite_mask & np.isfinite(y_pred_probs)
    y_true = y_true[finite_mask]
    y_pred_probs = y_pred_probs[finite_mask]
    unique_labels = np.unique(y_true)
    if unique_labels.size < 2:
        return 0.5
    if y_pred_probs.shape[1] == 2:
        return sk_metrics.roc_auc_score(y_true, y_pred_probs[:, 1])
    return sk_metrics.roc_auc_score(
        y_true,
        y_pred_probs,
        multi_class="ovr",
        average="macro",
    )


def _suggest_lstm_optuna_params(trial):
    attention = trial.suggest_categorical("attention", [False, True])
    params = dict(config.default_params["lstm"])
    params["lr"] = trial.suggest_float("lr", 1e-5, 5e-4, log=True)
    params["weight_decay"] = trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True)
    params["lstm_hidden_size"] = trial.suggest_categorical("lstm_hidden_size", [16, 32, 64, 128])
    params["dropout"] = trial.suggest_float("dropout", 0.1, 0.6)
    params["attention"] = attention
    if attention:
        params["attention_heads"] = trial.suggest_categorical("attention_heads", [2, 4, 8])
        params["attention_dropout"] = trial.suggest_float("attention_dropout", 0.05, 0.3)
    else:
        params["attention_heads"] = config.default_params["lstm"].get("attention_heads", 4)
        params["attention_dropout"] = config.default_params["lstm"].get("attention_dropout", 0.1)
    return params


def save_binary_classification_artifacts(df_all: pd.DataFrame, args, timestamp: str):
    """Save ROC/PR/confusion-matrix/threshold-report artifacts for binary classification."""
    required_cols = {"True_Label", "Predicted_Label"}
    if not required_cols.issubset(df_all.columns):
        logger.warning("Missing required columns for binary artifacts. Skipping extra reports.")
        return

    prob_cols = sorted([c for c in df_all.columns if c.startswith("Prob_Class_")])
    if "Prob_Class_1" in df_all.columns:
        y_scores = df_all["Prob_Class_1"].apply(_safe_positive_probability).astype(float).to_numpy()
    elif prob_cols:
        y_scores = df_all[prob_cols[-1]].apply(_safe_positive_probability).astype(float).to_numpy()
    else:
        logger.warning("No probability columns found. Skipping ROC/PR/threshold artifacts.")
        return

    y_true = df_all["True_Label"].astype(int).to_numpy()
    if len(np.unique(y_true)) < 2:
        logger.warning("Only one class found in y_true. Skipping binary classification artifacts.")
        return

    output_dir = get_run_output_dir("reports")
    os.makedirs(output_dir, exist_ok=True)

    # ROC
    fpr, tpr, roc_thresholds = sk_metrics.roc_curve(y_true, y_scores)
    roc_auc = sk_metrics.auc(fpr, tpr)
    plt.figure(figsize=(7, 6))
    plt.plot(fpr, tpr, label=f"ROC (AUC={roc_auc:.4f})", linewidth=2)
    plt.plot([0, 1], [0, 1], linestyle="--", linewidth=1.5, color="gray", label="Chance")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Cross-Validation ROC (Binary)")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    roc_path = os.path.join(output_dir, f"cv_binary_roc_{args.model}_{args.wordvectors}_{timestamp}.png")
    plt.tight_layout()
    plt.savefig(roc_path, dpi=300, bbox_inches="tight")
    plt.close()

    # Precision-Recall
    precision, recall, pr_thresholds = sk_metrics.precision_recall_curve(y_true, y_scores)
    ap = sk_metrics.average_precision_score(y_true, y_scores)
    plt.figure(figsize=(7, 6))
    plt.plot(recall, precision, label=f"PR (AP={ap:.4f})", linewidth=2)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Cross-Validation Precision-Recall (Binary)")
    plt.legend(loc="lower left")
    plt.grid(alpha=0.3)
    pr_path = os.path.join(output_dir, f"cv_binary_pr_{args.model}_{args.wordvectors}_{timestamp}.png")
    plt.tight_layout()
    plt.savefig(pr_path, dpi=300, bbox_inches="tight")
    plt.close()

    # Threshold scan + best threshold by Youden's J
    eval_thresholds = np.linspace(0.05, 0.95, 19)
    rows = []
    for thr in eval_thresholds:
        y_pred = (y_scores >= thr).astype(int)
        rows.append({
            "threshold": float(thr),
            "accuracy": sk_metrics.accuracy_score(y_true, y_pred),
            "precision": sk_metrics.precision_score(y_true, y_pred, zero_division=0),
            "recall": sk_metrics.recall_score(y_true, y_pred, zero_division=0),
            "f1": sk_metrics.f1_score(y_true, y_pred, zero_division=0),
        })
    threshold_df = pd.DataFrame(rows)
    threshold_path = os.path.join(output_dir, f"cv_threshold_scan_{args.model}_{args.wordvectors}_{timestamp}.csv")
    threshold_df.to_csv(threshold_path, index=False)

    youden = tpr - fpr
    best_idx = int(np.argmax(youden))
    best_threshold = float(roc_thresholds[best_idx])
    y_pred_best = (y_scores >= best_threshold).astype(int)

    # Confusion matrix at best threshold
    cm = sk_metrics.confusion_matrix(y_true, y_pred_best, labels=[0, 1])
    plt.figure(figsize=(6, 5))
    plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title(f"Confusion Matrix @ thr={best_threshold:.4f}")
    plt.colorbar()
    tick_marks = np.arange(2)
    plt.xticks(tick_marks, ["Pred 0", "Pred 1"])
    plt.yticks(tick_marks, ["True 0", "True 1"])
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center")
    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    cm_path = os.path.join(output_dir, f"cv_confusion_matrix_{args.model}_{args.wordvectors}_{timestamp}.png")
    plt.tight_layout()
    plt.savefig(cm_path, dpi=300, bbox_inches="tight")
    plt.close()

    report = sk_metrics.classification_report(y_true, y_pred_best, digits=4)
    report_path = os.path.join(output_dir, f"cv_classification_report_{args.model}_{args.wordvectors}_{timestamp}.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"ROC-AUC: {roc_auc:.6f}\n")
        f.write(f"Average Precision: {ap:.6f}\n")
        f.write(f"Best threshold (Youden's J): {best_threshold:.6f}\n\n")
        f.write(report)

    logger.info(f"Saved binary artifacts: ROC={roc_path}, PR={pr_path}, CM={cm_path}, threshold_scan={threshold_path}, report={report_path}")


def _setup_training_diag_logger(args, config):
    """Create a dedicated diagnostics logger for training params/results."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    diag_dir = get_run_output_dir("logs", "training_diagnostics")
    os.makedirs(diag_dir, exist_ok=True)
    diag_path = os.path.join(
        diag_dir,
        f"diag_{args.model}_{args.wordvectors}_{config.label}_{ts}.log",
    )
    logger_name = f"training_diag_{ts}"
    diag_logger = logging.getLogger(logger_name)
    diag_logger.setLevel(logging.INFO)
    diag_logger.propagate = False
    diag_logger.handlers.clear()
    handler = logging.FileHandler(diag_path, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    diag_logger.addHandler(handler)
    return diag_logger, diag_path


def _setup_nonfinite_diag_logger(args, config):
    """Create a dedicated diagnostics logger for non-finite / Optuna failure traces."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    diag_dir = get_run_output_dir("logs", "nonfinite_diagnostics")
    os.makedirs(diag_dir, exist_ok=True)
    diag_path = os.path.join(
        diag_dir,
        f"nonfinite_{args.model}_{args.wordvectors}_{config.label}_{ts}.log",
    )
    logger_name = f"nonfinite_diag_{ts}"
    diag_logger = logging.getLogger(logger_name)
    diag_logger.setLevel(logging.INFO)
    diag_logger.propagate = False
    diag_logger.handlers.clear()
    handler = logging.FileHandler(diag_path, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    diag_logger.addHandler(handler)
    return diag_logger, diag_path


def _get_pretrained_models():
    for i in range(NUM_TUNE_SETS):
        pretrained_model = copy.deepcopy(MODEL_CLASS)
        yield pretrained_model.pretrain_model(
                    pretrain_dataset,
                    epochs=1,
                    device=device,
                    config=parameter_sample[i],
                )


def replicate_pretrained_models():
    for i in range(NUM_FOLDS**2):
        yield _get_pretrained_models()


NUM_FOLDS = args.num_folds
NUM_TUNE_SETS = args.tunesets
BATCH_SUBJECTS = args.batch_subjects
EXTERNAL_MODELS_AVAILABLE = True
for key, value in vars(config).items():
    if key == "hyperparameter_space":
        continue
    logger.info(f"config.{key}: {value}")
logger.info(f"run_output_dir: {get_run_output_dir()}")
# logger.info(f"tune: {args.tune}")
# logger.info(f"batch subjects: {BATCH_SUBJECTS}")
# logger.info(f"Number of folds: {NUM_FOLDS}")
# logger.info(f"Number of tuning sets: {NUM_TUNE_SETS}")
# logger.info(f"Device being used: {device}")
# logger.info(f"Random seed: {args.seed}")
# logger.info(f"Pretraining enabled: {args.pretrain}")
# logger.info(f"Test mode enabled: {args.TEST}")
# logger.info(f"Plotting enabled: {args.plot}")
# logger.info(f"Smash mode enabled: {args.smash}")
# logger.info(f"Model type: {args.model}")
# logger.info(f"Word vector type: {args.wordvectors}")
# logger.info(f"Mission type: {args.mission}")
# logger.info(f"Number of test subjects: {args.test_num}")
# logger.info(f"Number of classes: {args.class_num}")
# logger.info(f"Label: {args.label}")
# logger.info(f"Attention mechanism: {args.attention}")
# logger.info(f"SHAP analysis: {args.shap}")
# logger.info(f"LSTM hidden state analysis: {args.hidden_state}")

if args.load_params and os.path.exists(args.load_params):
    logger.info(f"Loading tuned parameters from {args.load_params}")
    config.loaded_params = load_tuned_parameters(args.load_params)
    if config.loaded_params is not None:
        logger.info(f"Successfully loaded {len(config.loaded_params)} parameter sets")
    else:
        logger.warning("Failed to load parameters, will use default parameters")
        config.loaded_params = None
else:
    if args.load_params:
        logger.warning(f"Parameter file {args.load_params} not found, will use default parameters")
    config.loaded_params = None

if args.wordvectors == "none":
    vectors = data.NoWordVectors
elif args.wordvectors == "bert":
    vectors = data.BertWordVectors
elif args.wordvectors == "bertmeandiff":
    vectors = data.BertMeandiffWordVectors
elif args.wordvectors == "bertpca":
    vectors = data.BertPCAWordVectors
elif args.wordvectors == "lingfeat":
    vectors = data.LingFeatWordVectors
else:
    raise ValueError(f"Unknown word vector: '{args.wordvectors}'")

logger.info(f"using word vectors: {args.wordvectors}")

# ROC鍜岄娴嬪璞″皢鍦╩ain鍑芥暟涓疄渚嬪寲

if args.save_errors is not None:
    args.save_errors.write("subj,y_pred,y_true\n")

if config.tune:
    used_test_params = []
    parameter_sample = [
        get_params(config.hyperparameter_space[args.model]) for _ in range(NUM_TUNE_SETS)
    ]

if args.pretrain:
    # for pretraining
    # hack to reduce word vectors to same size without training mean difference encoder
    if args.wordvectors == "bertmeandiff":
        pretrain_vectors = data.BertPCAWordVectors
    else:
        pretrain_vectors = vectors
    log_transform = lambda x: np.log(float(x)) if float(x) >= 1 else 0
    preprocessing_steps = {
        # 鐢ㄧ殑鎵€鏈塮eatures
        feature: log_transform for feature in config.features
    }
    pretraining_preprocessor = data.PretrainingDataPreprocessor(
        config.features,
        preprocessing=preprocessing_steps,
        word_vector_type=pretrain_vectors
    )
    pretraining_word_vector_model = pretraining_preprocessor.train_word_vector_model(folds=range(NUM_FOLDS))
    pretrain_dataset = data.PretrainingDataset(
        pretraining_preprocessor,
        pretraining_word_vector_model,
    )
    mean, sd = getmeansd(pretrain_dataset, batch=False)
    pretrain_dataset.standardize(mean, sd)
    if config.tune:
        logger.info(f"Pretraining {NUM_TUNE_SETS} models...")
        pretrained_model_generator = replicate_pretrained_models()  # get generator of N_TUNE_SET models
        # pretrained_model_list = tee(pretrained_model_generator, NUM_FOLDS*NUM_FOLDS-1)  # replicate generator
    else:
        logger.info('Pretraining one model')
        pretrained_model = copy.deepcopy(MODEL_CLASS)
        best_pretrained_model = pretrained_model.pretrain_model(
            pretrain_dataset,
            epochs=1000,
            device=device,
            config=config.default_params[args.model],
        )



def main():
    diag_logger = None
    nonfinite_logger = None
    try:
        if args.model == "sentence_sequence_lstm":
            from sentence_sequence_lstm import run_sentence_sequence_experiment

            return run_sentence_sequence_experiment(args, config)

        diag_logger, diag_log_path = _setup_training_diag_logger(args, config)
        nonfinite_logger, nonfinite_log_path = _setup_nonfinite_diag_logger(args, config)
        logger.info(f"Training diagnostics log: {diag_log_path}")
        logger.info(f"Non-finite diagnostics log: {nonfinite_log_path}")
        diag_logger.info(f"RUN_START model={args.model} wordvectors={args.wordvectors} mission={config.mission}")
        diag_logger.info(f"ARGS {json.dumps(vars(args), default=str)}")
        config_snapshot = {k: v for k, v in vars(config).items() if k != "hyperparameter_space"}
        diag_logger.info(f"CONFIG {json.dumps(config_snapshot, default=str)}")
        diag_logger.info(f"NONFINITE_DIAG_FILE {nonfinite_log_path}")
        if nonfinite_logger is not None:
            nonfinite_logger.info(f"RUN_START model={args.model} wordvectors={args.wordvectors} mission={config.mission}")
            nonfinite_logger.info(f"ARGS {json.dumps(vars(args), default=str)}")
            nonfinite_logger.info(f"CONFIG {json.dumps(config_snapshot, default=str)}")

        if args.smash:
            logger.info("Analyze 5 runs seperately")
            runtime = [1,2,3,4,5]
        else:
            logger.info("Analyze 5 runs together")
            runtime = [0]
        diag_logger.info(f"RUNTIME {runtime}")
        summary_rows = []
        
        # 鍒涘缓鍏ㄥ眬鍙鍖栧櫒鏉ヨ褰曟暣涓缁冭繃绋嬬殑鎹熷け
        global_visualizer = TrainingVisualizer(save_dir=get_run_output_dir("plots", "global_training_plots"))
        
        # 鍒濆鍖杦andb锛堟牴鎹弬鏁版帶鍒讹級
        wandb_logger = WandBLogger.get_instance()
        if config.wandb:
            wandb_logger.enable()
            wandb_config = create_wandb_config(args, config)
            wandb_logger.project_name = "dyslexia-seqmod"
            wandb_logger.run_name = f"{args.model}_{args.wordvectors}"
            wandb_logger.config = wandb_config
            wandb_logger.init_wandb()
            logger.info("WandB logging enabled")
        else:
            wandb_logger.disable()
            logger.info("WandB logging disabled")
        
        # ROC objects
        overall_roc = None
        roc_runs = []
        if config.mission == "classification":
            if args.smash:
                overall_roc = roc.ROC(f"{args.model}_overall", args.wordvectors, args.tune)
        elif args.plot:
            predict = PRE(args.model, args.wordvectors, args.tune, args.smash)
        
        if args.smash:
            logger.info("Smash mode: Loading all data once...")
            log_transform = lambda x: np.log(float(x)) if isinstance(x, (int, float)) and float(x) >= 1 else x        
            preprocessing_steps = {
                feature: log_transform for feature in config.features
            }
            
            logger.info("Creating EyetrackingDataPreprocessor for all data...")
            preprocessor = data.EyetrackingDataPreprocessor(
                config.features,
                preprocessing=preprocessing_steps,
                word_vector_type=vectors,
                num_folds=NUM_FOLDS,
                test=config.test,
                run=0,
            )
            logger.info("Preprocessor initialized successfully for all data.")
        
        # Create shared model in smash mode
        shared_model = None
        if args.smash:
            logger.info("Smash mode enabled - creating shared model instance for all runs")
            shared_model = copy.deepcopy(MODEL_CLASS)
        
        # Initialize cross-fold prediction collectors
        all_fold_sentence_predictions = []
        all_fold_subject_predictions = []
        all_run_shap_results = []
        all_run_shap_feature_names = None
        
        for run in runtime:
            logger.info(f"Running round: {run}")
            logger.info("Starting main execution...")
            run_roc = None
            run_shap_results = []
            run_shap_feature_names = None
            if config.mission == "classification":
                roc_model_name = f"{args.model}_run{run}" if args.smash else args.model
                run_roc = roc.ROC(roc_model_name, args.wordvectors, args.tune, run_id=run if args.smash else None)
            
            # 濡傛灉涓嶆槸smash妯″紡锛屾瘡涓猺un鍗曠嫭鍔犺浇鏁版嵁
            if not args.smash:
                logger.info("Initializing preprocessing steps...")
                log_transform = lambda x: np.log(float(x)) if isinstance(x, (int, float)) and float(x) >= 1 else x        
                preprocessing_steps = {
                    feature: log_transform for feature in config.features
                }
                
                logger.info("Creating EyetrackingDataPreprocessor...")
                preprocessor = data.EyetrackingDataPreprocessor(
                    config.features,
                    preprocessing=preprocessing_steps,
                    word_vector_type=vectors,
                    num_folds=NUM_FOLDS,
                    test=config.test,
                    run=run,
                )
                logger.info("Preprocessor initialized successfully.")

            # test:dev:train = 1:1:8
            test_accuracies = []
            
            logger.info(f"Starting cross-validation with {NUM_FOLDS} folds...")
            for test_fold in range(NUM_FOLDS):
                logger.info(f"Processing test fold {test_fold + 1}/{NUM_FOLDS}...")
                parameter_evaluations = np.zeros(shape=(NUM_FOLDS, NUM_TUNE_SETS))
                if config.tune:
                    logger.info("Tuning mode enabled. Starting fine-tuning...")
                    use_optuna_search = (
                        config.optuna
                        and args.model == "lstm"
                        and config.mission == "classification"
                        and optuna is not None
                        and not args.pretrain
                    )
                    if config.optuna and optuna is None:
                        logger.warning("Optuna requested but not installed; falling back to random search.")
                    if config.optuna and args.pretrain:
                        logger.warning("Optuna path currently skips pretraining; falling back to random search.")

                    if use_optuna_search:
                        logger.info(
                            f"Using Optuna for LSTM inner-loop tuning with objective=dev AUC, "
                            f"trials={config.optuna_trials}, sampled_dev_folds={config.optuna_dev_folds}"
                        )

                        def objective(trial):
                            try:
                                params = _suggest_lstm_optuna_params(trial)
                                fold_aucs = []
                                dev_fold_candidates = [f for f in range(NUM_FOLDS) if f != test_fold]
                                if config.optuna_dev_folds and config.optuna_dev_folds > 0:
                                    k_dev = min(config.optuna_dev_folds, len(dev_fold_candidates))
                                    rng = random.Random(config.seed + test_fold + trial.number + run * 1000)
                                    sampled_dev_folds = rng.sample(dev_fold_candidates, k=k_dev)
                                else:
                                    sampled_dev_folds = dev_fold_candidates

                                logger.info(
                                    f"Optuna trial {trial.number} run={run} test_fold={test_fold}: "
                                    f"sampled dev folds={sampled_dev_folds}"
                                )

                                for dev_fold in sampled_dev_folds:
                                    params_with_context = dict(params)
                                    params_with_context["debug_context"] = (
                                        f"trial={trial.number} run={run} test_fold={test_fold} dev_fold={dev_fold}"
                                    )
                                    params_with_context["nonfinite_logger_name"] = (
                                        nonfinite_logger.name if nonfinite_logger is not None else ""
                                    )
                                    train_folds = [
                                        fold for fold in range(NUM_FOLDS)
                                        if fold != test_fold and fold != dev_fold
                                    ]
                                    word_vector_model = preprocessor.train_word_vector_model(folds=train_folds)
                                    train_dataset = data.EyetrackingDataset(
                                        preprocessor,
                                        word_vector_model,
                                        folds=train_folds,
                                        batch_subjects=BATCH_SUBJECTS,
                                        run=run if args.smash else 0,
                                    )
                                    mean, sd = getmeansd(train_dataset, batch=BATCH_SUBJECTS)
                                    train_dataset.standardize(mean, sd)
                                    dev_dataset = data.EyetrackingDataset(
                                        preprocessor,
                                        word_vector_model,
                                        folds=[dev_fold],
                                        batch_subjects=BATCH_SUBJECTS,
                                        run=run if args.smash else 0,
                                    )
                                    dev_dataset.standardize(mean, sd)

                                    running_model = copy.deepcopy(MODEL_CLASS)
                                    model = running_model.train_model(
                                        train_dataset,
                                        min_epochs=config.tune_minepoch,
                                        max_epochs=config.tune_maxepoch,
                                        dev_data=dev_dataset,
                                        pretrained_model=None,
                                        device=device,
                                        config=params_with_context,
                                        visualizer=None,
                                        save_training_artifacts=False,
                                    )
                                    y_preds, y_trues, _, _ = model.predict_probs(
                                        dev_dataset,
                                        device=device,
                                        per_subj=BATCH_SUBJECTS,
                                    )
                                    if y_preds is None or y_trues is None or len(y_preds) == 0 or len(y_trues) == 0:
                                        logger.warning(
                                            f"Optuna trial {trial.number} run={run} test_fold={test_fold} dev_fold={dev_fold}: "
                                            f"empty dev predictions; returning poor score."
                                        )
                                        return 0.0
                                    fold_auc = _compute_auc_score(y_trues, y_preds)
                                    if not np.isfinite(fold_auc):
                                        logger.warning(
                                            f"Optuna trial {trial.number} run={run} test_fold={test_fold} dev_fold={dev_fold}: "
                                            f"non-finite dev AUC; returning poor score."
                                        )
                                        return 0.0
                                    fold_aucs.append(fold_auc)
                                    trial.report(float(np.mean(fold_aucs)), len(fold_aucs))
                                    if trial.should_prune():
                                        raise optuna.TrialPruned()
                                return float(np.mean(fold_aucs)) if fold_aucs else 0.5
                            except optuna.TrialPruned:
                                raise
                            except Exception as e:
                                logger.warning(
                                    f"Optuna trial {trial.number} run={run} test_fold={test_fold} failed during objective evaluation: {e}"
                                )
                                return 0.0

                        sampler = optuna.samplers.TPESampler(seed=config.seed + test_fold + run * 1000)
                        study = optuna.create_study(direction="maximize", sampler=sampler)
                        study.optimize(objective, n_trials=config.optuna_trials, show_progress_bar=False)
                        params_test = dict(config.default_params[args.model])
                        params_test.update(study.best_trial.params)
                        if not params_test.get("attention", False):
                            params_test.setdefault("attention_heads", config.default_params["lstm"].get("attention_heads", 4))
                            params_test.setdefault("attention_dropout", config.default_params["lstm"].get("attention_dropout", 0.1))
                        used_test_params.append(params_test)
                        logger.info(
                            f"Best Optuna params for fold {test_fold + 1}: {params_test} "
                            f"(best dev AUC={study.best_value:.4f})"
                        )
                        diag_logger.info(
                            f"FOLD_{test_fold}_OPTUNA_BEST run={run} value={study.best_value:.6f} "
                            f"params={json.dumps(study.best_trial.params, default=str)}"
                        )
                    else:
                        for dev_fold in range(NUM_FOLDS):
                            if args.pretrain:
                                logger.info("Loading pre-trained models...")
                                pretrained_models = next(pretrained_model_generator)
                            if dev_fold == test_fold:
                                continue
                            logger.info(f"Processing dev fold {dev_fold + 1}/{NUM_FOLDS}...")
                            train_folds = [
                                fold
                                for fold in range(NUM_FOLDS)
                                if fold != test_fold and fold != dev_fold
                            ]
                            logger.info(f"Training on folds: {train_folds}")

                            logger.info("Training word vector model...")
                            word_vector_model = preprocessor.train_word_vector_model(
                                folds=train_folds
                            )
                            logger.info("Word vector model trained successfully.")

                            logger.info("Creating training dataset...")
                            train_dataset = data.EyetrackingDataset(
                                preprocessor,
                                word_vector_model,
                                folds=train_folds,
                                batch_subjects=BATCH_SUBJECTS,
                                run=run if args.smash else 0,
                            )
                            mean, sd = getmeansd(train_dataset, batch=BATCH_SUBJECTS)
                            train_dataset.standardize(mean, sd)
                            logger.info("Training dataset created and standardized.")

                            logger.info("Creating dev dataset...")
                            dev_dataset = data.EyetrackingDataset(
                                preprocessor,
                                word_vector_model,
                                folds=[dev_fold],
                                batch_subjects=BATCH_SUBJECTS,
                                run=run if args.smash else 0,
                            )
                            dev_dataset.standardize(mean, sd)
                            logger.info("Dev dataset created and standardized.")

                            for tune_set in range(NUM_TUNE_SETS):
                                if tune_set % 20 == 0:
                                    logger.info(f"Tuning set {tune_set + 1}/{NUM_TUNE_SETS}...")
                                if args.smash and shared_model is not None:
                                    running_model = shared_model
                                    logger.info("Using shared model instance for tuning")
                                else:
                                    running_model = copy.deepcopy(MODEL_CLASS)
                                if args.pretrain:
                                    pretrained_model = next(pretrained_models)
                                else:
                                    pretrained_model = None

                                logger.info("Training model...")
                                global_visualizer.set_current_fold(dev_fold)
                                model = running_model.train_model(
                                    train_dataset,
                                    min_epochs=config.tune_minepoch,
                                    max_epochs=config.tune_maxepoch,
                                    dev_data=dev_dataset,
                                    pretrained_model=pretrained_model,
                                    device=device,
                                    config=parameter_sample[tune_set],
                                    visualizer=None,
                                    save_training_artifacts=False,
                                )
                                logger.info("Model trained successfully.")

                                tune_accuracy = model.evaluate(
                                    data=dev_dataset,
                                    device=device,
                                    metric="mse" if config.mission == "prediction" else "accuracy",
                                    per_subj=BATCH_SUBJECTS,
                                )
                                parameter_evaluations[dev_fold, tune_set] = tune_accuracy
                                logger.info(f"Tuning set {tune_set + 1} completed.")

                        logger.info("Selecting best parameter set...")
                        mean_dev_accuracies = np.mean(parameter_evaluations, axis=0)
                        best_parameter_set = np.argmax(mean_dev_accuracies)
                        params_test = parameter_sample[best_parameter_set]
                        logger.info(f"Best parameter set for fold {test_fold + 1}: {params_test}")
                        used_test_params.append(params_test)

                    if args.pretrain:
                        logger.info("Pretraining model with best parameters...")
                        if args.smash and shared_model is not None:
                            pretrained_model = shared_model
                            logger.info("Using shared model instance for pretraining")
                        else:
                            pretrained_model = copy.deepcopy(MODEL_CLASS)
                        best_pretrained_model = pretrained_model.pretrain_model(
                            pretrain_dataset,
                            epochs=200,
                            device=device,
                            config=params_test,
                        )
                        logger.info("Pretraining completed.")
                    else:
                        best_pretrained_model = None
                else:
                    logger.info("Skipping tuning. Using default parameters.")
                    if config.loaded_params and test_fold < len(config.loaded_params):
                        params_test = config.loaded_params[test_fold]
                        logger.info(f"Using loaded parameters for fold {test_fold}: {params_test}")
                    else:
                        params_test = config.default_params[args.model]
                        logger.info(f"Using default parameters for fold {test_fold}: {params_test}")
                    best_pretrained_model = None
                diag_logger.info(
                    f"FOLD_{test_fold}_PARAM_SOURCE "
                    f"{'tuned' if config.tune else ('loaded' if config.loaded_params and test_fold < len(config.loaded_params) else 'default')} "
                    f"params={json.dumps(params_test, default=str)}"
                )

                # If tune: train using best feature set over dev sets, else: train using default parameters
                # Use fold next to test fold for early stopping

                if args.model == "lstm" and isinstance(params_test, dict):
                    params_test = dict(params_test)
                    params_test["nonfinite_logger_name"] = (
                        nonfinite_logger.name if nonfinite_logger is not None else ""
                    )
                    configured_lr = float(params_test.get("lr", 0.0))
                    min_safe_lr = 1e-4
                    target_lr = 3e-4
                    if configured_lr < min_safe_lr:
                        logger.warning(
                            f"Fold {test_fold}: lr={configured_lr:.2e} too small for stable LSTM training, "
                            f"override to {target_lr:.2e}"
                        )
                        params_test["lr"] = target_lr
                    params_test.setdefault("weight_decay", 1e-4)
                    params_test.setdefault("dropout", 0.3)
                    params_test.setdefault("lstm_hidden_size", 64)
                    params_test["attention"] = bool(args.attention)
                    if params_test["attention"]:
                        params_test.setdefault(
                            "attention_heads",
                            config.default_params["lstm"].get("attention_heads", 4),
                        )
                        params_test.setdefault(
                            "attention_dropout",
                            config.default_params["lstm"].get("attention_dropout", 0.1),
                        )
                    logger.info(f"Fold {test_fold}: effective LSTM params: {params_test}")
                diag_logger.info(f"FOLD_{test_fold}_EFFECTIVE_PARAMS {json.dumps(params_test, default=str)}")

                if args.smash and shared_model is not None:
                    running_model = shared_model
                    logger.info("Using shared model instance for final training")
                else:
                    running_model = copy.deepcopy(MODEL_CLASS)
                logger.info("Preparing datasets for final training and evaluation...")
                dev_fold = (test_fold + 1) % NUM_FOLDS
                train_folds = [
                    fold for fold in range(NUM_FOLDS) if fold != test_fold and fold != dev_fold
                ]
                logger.info(f"train_folds: {train_folds}")
                diag_logger.info(
                    f"FOLD_{test_fold}_SPLIT run={run} train_folds={train_folds} dev_fold={dev_fold} test_fold={test_fold}"
                )
                word_vector_model = preprocessor.train_word_vector_model(folds=train_folds)
                train_dataset = data.EyetrackingDataset(
                    preprocessor,
                    word_vector_model,
                    folds=train_folds,
                    batch_subjects=BATCH_SUBJECTS,
                    run=run if args.smash else 0,  # 鍦╯mash妯″紡涓嬩紶閫抮un鍙傛暟
                )
                mean, sd = getmeansd(train_dataset, batch=BATCH_SUBJECTS)
                train_dataset.standardize(mean, sd)
                dev_dataset = data.EyetrackingDataset(
                    preprocessor,
                    word_vector_model,
                    folds=[dev_fold],
                    batch_subjects=BATCH_SUBJECTS,
                    run=run if args.smash else 0,  # 鍦╯mash妯″紡涓嬩紶閫抮un鍙傛暟
                )
                dev_dataset.standardize(mean, sd)
                test_dataset = data.EyetrackingDataset(
                    preprocessor,
                    word_vector_model,
                    folds=[test_fold],
                    batch_subjects=BATCH_SUBJECTS,
                    run=run if args.smash else 0,  # 鍦╯mash妯″紡涓嬩紶閫抮un鍙傛暟
                )
                test_dataset.standardize(mean, sd)

                logger.info("Training final model...")
                model = running_model.train_model(
                    train_dataset,
                    min_epochs=config.final_minepoch,
                    max_epochs=config.final_maxepoch,
                    dev_data=dev_dataset,
                    pretrained_model=best_pretrained_model,
                    device=device,
                    config=params_test,
                    visualizer=global_visualizer,
                    fold=f"run{run}_fold{test_fold}",
                    save_training_artifacts=True,
                )
                logger.info(f'test accuraccy fold , {test_fold}')
                logger.info(f"Final model trained for test fold {test_fold + 1}.")
                logger.info("Evaluating model on test dataset...")
                capture_hidden = (args.model == "lstm" and config.mission == "classification" and config.hidden_state)
                test_accuracy = model.evaluate(
                    test_dataset,
                    device=device,
                    metric="all",
                    per_subj=BATCH_SUBJECTS,
                    capture_hidden_states=capture_hidden
                )
                if config.mission == "classification":
                    if not isinstance(test_accuracy, (list, tuple, np.ndarray)) or len(test_accuracy) < 4:
                        logger.warning(
                            f"Fold {test_fold} run={run}: unexpected classification metric output {test_accuracy}; "
                            f"padding to zeros."
                        )
                        test_accuracy = (0.0, 0.0, 0.0, 0.0)
                    logger.info(f"Test accuracy for fold {test_fold} accuracy, precision, recall, f1: {test_accuracy}")
                    diag_logger.info(
                        f"FOLD_{test_fold}_RESULT run={run} "
                        f"accuracy={test_accuracy[0]:.6f} precision={test_accuracy[1]:.6f} "
                        f"recall={test_accuracy[2]:.6f} f1={test_accuracy[3]:.6f}"
                    )
                else:
                    logger.info(f"Test accuracy for fold {test_fold} MSE, MAE, R虏, MAPE, Median Absolute Error: {test_accuracy}")
                    diag_logger.info(f"FOLD_{test_fold}_RESULT run={run} regression_metrics={test_accuracy}")
                test_accuracies.append(test_accuracy)
                
                # 璁板綍姣忎釜fold鐨勬祴璇曠粨鏋滃埌wandb
                wandb_logger.log_fold_results(test_fold, test_accuracy, config.mission)
                
                # 鍦ㄦ瘡涓猣old缁撴潫鍚庢竻绌哄綋鍓峟old鐨勫彲瑙嗗寲鏁版嵁
                if NEW_PREDICTION_FEATURES_AVAILABLE:
                    try:
                        logger.info(f"Collecting predictions for fold {test_fold + 1}...")
                        # 鑾峰彇娴嬭瘯闆嗕笂鐨勫弻绾у埆棰勬祴缁撴灉
                        test_results = get_both_level_predictions(
                            model, 
                            test_dataset, 
                            device=device
                        )
                        
                        # 涓哄彞瀛愮骇鍒娴嬫坊鍔爁old淇℃伅
                        sentence_level_preds = test_results['sentence_level']
                        for i in range(len(sentence_level_preds['predictions'])):
                            sentence_info = sentence_level_preds['info'][i]
                            all_fold_sentence_predictions.append({
                                'fold': test_fold,
                                'run': run,  # 娣诲姞run淇℃伅
                                'subject': sentence_level_preds['subjects'][i],
                                'prediction': sentence_level_preds['predictions'][i],
                                'true_label': sentence_level_preds['true_labels'][i],
                                'prediction_type': sentence_info['prediction_type'],
                                'batch_idx': sentence_info['batch_idx'],
                                'sample_idx': sentence_info['sample_idx_in_batch'],
                                'text_id': sentence_info.get('text_id', None),
                                'sentence_id': sentence_info.get('sentence_id', None)
                            })
                        
                        # 涓鸿璇曠骇鍒娴嬫坊鍔爁old淇℃伅
                        subject_level_preds = test_results['subject_level']
                        for i in range(len(subject_level_preds['predictions'])):
                            all_fold_subject_predictions.append({
                                'fold': test_fold,
                                'run': run,  # 娣诲姞run淇℃伅
                                'subject': subject_level_preds['subjects'][i],
                                'prediction': subject_level_preds['predictions'][i],
                                'predicted_class': subject_level_preds['predicted_classes'][i],
                                'true_label': subject_level_preds['true_labels'][i]
                            })
                        
                        logger.info(f"Collected predictions from fold {test_fold + 1}")
                        
                    except Exception as e:
                        logger.error(f"Error in dual-level prediction for fold {test_fold}: {e}")
                        import traceback
                        logger.error(traceback.format_exc())
                
                # 娉ㄦ剰鍔涙満鍒躲€侀殣钘忕姸鎬併€丼HAP鍒嗘瀽锛堜粎瀵筁STM妯″瀷涓斿垎绫讳换鍔★級
                if args.model == "lstm" and config.mission == "classification":
                    logger.info("Running interpretability analysis...")
                    
                    if config.L1 and config.demo:
                        base_feature_names = config.features + config.L1plusdemo
                    elif config.L2 and config.LHQ:
                        base_feature_names = config.features + config.L2changelable
                    else:
                        base_feature_names = config.features
                    feature_names = getattr(preprocessor, "_features", base_feature_names)
                    
                    if config.attention:
                        logger.info("Running attention analysis...")
                        attention_analyzer = create_attention_analyzer(model, feature_names)
                        attention_analysis = attention_analyzer.analyze_attention(test_dataset, device=device)
                        
                        if "error" not in attention_analysis:                            
                            if not hasattr(model, '_attention_analyzers'):
                                model._attention_analyzers = []
                            model._attention_analyzers.append(attention_analyzer)
                            logger.info(f"Attention analysis stored for fold {test_fold}")
                    
                    if config.hidden_state:
                        logger.info("Running LSTM hidden state analysis...")
                        try:
                            if hasattr(model, 'save_lstm_outputs_flag'):
                                model.save_lstm_outputs_flag = (test_fold == NUM_FOLDS - 1)
                                logger.info(f"LSTM output saving {'enabled' if model.save_lstm_outputs_flag else 'disabled'} for fold {test_fold}")
                            
                            hidden_state_analyzer = create_lstm_hidden_analyzer(model)
                            # 浼犻€抮un鍜宖old鍙傛暟缁欏垎鏋愬櫒
                            hidden_state_analysis = hidden_state_analyzer.analyze_hidden_states(
                                test_dataset, device, run, test_fold, NUM_FOLDS
                            )
                            
                            if "error" not in hidden_state_analysis:
                                logger.info("LSTM hidden state analysis completed successfully")
                                
                                if not hasattr(model, '_hidden_state_analyzers'):
                                    model._hidden_state_analyzers = []
                                model._hidden_state_analyzers.append(hidden_state_analyzer)
                                logger.info(f"LSTM hidden state analysis stored for fold {test_fold}")
                                
                        except Exception as e:
                            logger.warning(f"LSTM hidden state analysis failed: {e}")
                            logger.info("Continuing with normal execution...")

                if config.mission == "classification" or args.plot:
                    logger.info("updating predict results...")
                    y_preds, y_trues, y_preds_class, subjs = model.predict_probs(
                            test_dataset,
                            device=device,
                            per_subj=BATCH_SUBJECTS,
                        )
                    if config.mission == "classification":
                        run_roc.get_tprs_aucs(y_trues, y_preds, test_fold)
                        if overall_roc is not None:
                            overall_roc.get_tprs_aucs(y_trues, y_preds, f"run{run}_fold{test_fold}")
                        
                        # 鏀堕泦棰勬祴缁撴灉鐢ㄤ簬鍚庣画淇濆瓨
                        if 'all_fold_predictions' not in locals():
                            all_fold_predictions = []
                        
                        # 涓烘瘡涓猻ubject鏋勫缓棰勬祴璁板綍
                        for i, subj in enumerate(subjs):
                            pred_record = {
                                'subject': subj,
                                'fold': test_fold,
                                'true_label': int(y_trues[i]) if isinstance(y_trues[i], (np.integer, np.floating)) else y_trues[i][0] if isinstance(y_trues[i], list) else int(y_trues[i]),
                                'predicted_label': int(y_preds_class[i]) if isinstance(y_preds_class[i], (np.integer, np.floating)) else int(y_preds_class[i][0]) if isinstance(y_preds_class[i], list) else int(y_preds_class[i]),
                                'probabilities': y_preds[i] if isinstance(y_preds[i], list) else y_preds[i].tolist()
                            }
                            all_fold_predictions.append(pred_record)
                    else:            
                        predict.update_regression_metrics(test_accuracies, y_trues, y_preds, fold=test_fold, run=run)

                if args.model == "lstm" and config.mission == "classification" and config.shap:
                    logger.info(f"Running SHAP analysis for run {run}, fold {test_fold}...")
                    try:
                        from shap_analyzer import create_shap_analyzer

                        if config.L1 and config.demo:
                            base_feature_names = config.features + config.L1plusdemo
                        elif config.L2 and config.LHQ:
                            base_feature_names = config.features + config.L2changelable
                        else:
                            base_feature_names = config.features
                        feature_names = getattr(preprocessor, "_features", base_feature_names)

                        shap_analyzer = create_shap_analyzer(model, feature_names)
                        shap_analysis = shap_analyzer.analyze_shap(
                            test_dataset,
                            device=device,
                            max_samples=config.shap_max_samples,
                        )

                        if "error" not in shap_analysis:
                            run_shap_results.extend(shap_analyzer.shap_results)
                            all_run_shap_results.extend(shap_analyzer.shap_results)
                            if run_shap_feature_names is None:
                                run_shap_feature_names = list(feature_names)
                            if all_run_shap_feature_names is None:
                                all_run_shap_feature_names = list(feature_names)
                            logger.info(f"SHAP analysis completed successfully for run {run}, fold {test_fold}")
                        else:
                            logger.warning(
                                f"SHAP analysis failed for run {run}, fold {test_fold}: {shap_analysis['error']}"
                            )

                    except Exception as e:
                        logger.warning(f"SHAP analysis failed for run {run}, fold {test_fold}: {e}")
            if config.tune:
                logger.info(f"Used test parameters: {used_test_params}")
                # 淇濆瓨璋冧紭鍚庣殑鍙傛暟
                pred_level = "subjectpred" if BATCH_SUBJECTS else "textpred"
                save_tuned_parameters(used_test_params, args, pred_level, run)
            if config.mission == "classification":
                mean_metrics = np.mean(test_accuracies, axis=0)
                sem_metrics = np.std(test_accuracies, axis=0) / np.sqrt(NUM_FOLDS)
                logger.info(
                    f"Mean test accuracies: {mean_metrics}, "
                    f"Standard deviations: {sem_metrics}"
                )
                diag_logger.info(
                    f"RUN_{run}_MEAN_METRICS accuracy={mean_metrics[0]:.6f} precision={mean_metrics[1]:.6f} "
                    f"recall={mean_metrics[2]:.6f} f1={mean_metrics[3]:.6f}"
                )
                diag_logger.info(
                    f"RUN_{run}_SEM_METRICS accuracy={sem_metrics[0]:.6f} precision={sem_metrics[1]:.6f} "
                    f"recall={sem_metrics[2]:.6f} f1={sem_metrics[3]:.6f}"
                )
                run_roc.compute_summary_stats()
                run_roc.save_curve_data()
                if args.plot:
                    run_roc.plot()
                if args.smash:
                    roc_runs.append(run_roc)
                logger.info(f"Run {run} AUC: {run_roc.mean_auc} 卤 {run_roc.std_auc}")
                diag_logger.info(f"RUN_{run}_AUC mean={run_roc.mean_auc:.6f} std={run_roc.std_auc:.6f}")
                logger.info("Saving final scores...")
                pred_level = "subjectpred" if BATCH_SUBJECTS else "textpred"
                final_scores_mean = np.mean(test_accuracies, axis=0)
                final_scores_std = np.std(test_accuracies, axis=0) / np.sqrt(NUM_FOLDS)
                final_scores_mean = np.insert(final_scores_mean, 0, run_roc.mean_auc, axis=0)
                final_scores_std = np.insert(final_scores_std, 0, run_roc.std_auc, axis=0)
                metrics_names = ["AUC", "Accuracy", "Precision", "Recall", "F1"]
                for i, metric in enumerate(metrics_names):
                    logger.info(f"{metric}: {final_scores_mean[i]:.4f} 卤 {final_scores_std[i]:.4f}")
                summary_rows.append(
                    {
                        "row_type": "run",
                        "run": run,
                        "auc_mean": float(run_roc.mean_auc),
                        "auc_std": float(run_roc.std_auc),
                        "accuracy_mean": float(final_scores_mean[1]),
                        "accuracy_std": float(final_scores_std[1]),
                        "balanced_accuracy_mean": float(final_scores_mean[3]),
                        "balanced_accuracy_std": float(final_scores_std[3]),
                        "precision_macro_mean": float(final_scores_mean[2]),
                        "precision_macro_std": float(final_scores_std[2]),
                        "macro_f1_mean": float(final_scores_mean[4]),
                        "macro_f1_std": float(final_scores_std[4]),
                    }
                )
                output_dir = get_run_output_dir("parameters")
                os.makedirs(output_dir, exist_ok=True)
                final_score_path = os.path.join(output_dir, f"runin{run}_{args.model}_{final_scores_mean}_{pred_level}_{args.wordvectors}.txt")
                with open(final_score_path, "w") as f:
                    out_str = ""
                    for i in range(len(final_scores_mean)):
                        metric_result = f"{metrics_names[i]}: {round(final_scores_mean[i], 2):1.2f} 卤 {round(final_scores_std[i], 2):1.2f}"
                        out_str += metric_result
                        if i < len(final_scores_mean) - 1:
                            out_str += " , "
                        else:
                            out_str += " | "
                    f.write(out_str)
                diag_logger.info(f"RUN_{run}_FINAL_SCORE_FILE {final_score_path}")
                # 璁板綍鏈€缁堢粨鏋滃埌wandb
                wandb_logger.log_final_results(final_scores_mean, final_scores_std, config.mission)
                logger.info("Final scores saved.")
            else:
                logger.info(
                    f"Mean test MSE, MAE, R虏, MAPE, Median Absolute Error: {np.mean(test_accuracies, axis=0)}, "
                    f"Standard deviations MSE, MAE, R虏, MAPE, Median Absolute Error: {np.std(test_accuracies, axis=0) / np.sqrt(NUM_FOLDS)}"
                )
                pred_level = "subjectpred" if BATCH_SUBJECTS else "textpred"
                final_scores_mean = np.mean(test_accuracies, axis=0)
                final_scores_std = np.std(test_accuracies, axis=0) / np.sqrt(NUM_FOLDS)

                metrics_names = ["MSE", "MAE", "R虏", "MAPE", "Median Absolute Error"]
                regression_score_path = build_run_output_path("parameters", f"runin{run}_{args.model}_scores_{pred_level}_{args.wordvectors}.txt")
                with open(regression_score_path, "w") as f:
                    out_str = ""
                    for i in range(len(final_scores_mean)):
                        metric_result = f"{metrics_names[i]}: {round(final_scores_mean[i], 2):1.2f} 卤 {round(final_scores_std[i], 2):1.2f}"
                        out_str += metric_result

                        if i < len(final_scores_mean) - 1:
                            out_str += " , "
                        else:
                            out_str += " | "

                        predict.update_metrics(
                            run,
                            metrics_names[i],
                            final_scores_mean[i],
                            final_scores_std[i],
                        )
                    f.write(out_str)
                    logger.info("Final scores for regression task saved.")
                    if args.plot:
                        predict.plot()
                        logger.info("All runs scatter plot saved.")
            logger.info(f"model parameters: {args.model} {pred_level} {args.wordvectors}, default_params: {params_test}")

            if args.model == "lstm" and config.mission == "classification" and config.shap and run_shap_results:
                logger.info(f"Saving aggregated SHAP analysis for run {run} across all test folds...")
                try:
                    from shap_analyzer import create_shap_analyzer

                    shap_path = get_run_output_dir("shap")
                    os.makedirs(shap_path, exist_ok=True)
                    run_shap_analyzer = create_shap_analyzer(model, run_shap_feature_names or [])
                    run_shap_analyzer.shap_results = list(run_shap_results)
                    run_shap_analyzer.save_analysis_report(output_dir=shap_path, run=run)
                    run_shap_analyzer.plot_shap_summary(
                        output_path=os.path.join(shap_path, f"shap_summary_run_{run}.png")
                    )
                    logger.info(f"Aggregated SHAP analysis saved successfully for run {run}")

                except Exception as e:
                    logger.warning(f"Aggregated SHAP analysis failed for run {run}: {e}")

        if config.mission == "classification" and overall_roc is not None:
            logger.info("Saving smash overall ROC summary across runs...")
            overall_roc.compute_summary_stats()
            overall_roc.save_curve_data()
            if args.plot:
                roc.ROC.plot_runs_together(
                    roc_runs,
                    args.model,
                    args.wordvectors,
                    args.tune,
                    output_dir="./data/image",
                    title=f"ROC Across 5 Runs {args.model} {args.wordvectors}",
                    show_std=False,
                )
            logger.info(f"Overall smash AUC: {overall_roc.mean_auc} 卤 {overall_roc.std_auc}")
            if diag_logger is not None:
                diag_logger.info(
                    f"OVERALL_SMASH_AUC mean={overall_roc.mean_auc:.6f} std={overall_roc.std_auc:.6f}"
                )
            summary_rows.append(
                {
                    "row_type": "overall_smash",
                    "run": "all",
                    "auc_mean": float(overall_roc.mean_auc),
                    "auc_std": float(overall_roc.std_auc),
                    "accuracy_mean": None,
                    "accuracy_std": None,
                    "balanced_accuracy_mean": None,
                    "balanced_accuracy_std": None,
                    "precision_macro_mean": None,
                    "precision_macro_std": None,
                    "macro_f1_mean": None,
                    "macro_f1_std": None,
                }
            )

        if args.model == "lstm" and config.mission == "classification" and config.shap and all_run_shap_results:
            logger.info("Saving aggregated SHAP analysis across all runs...")
            try:
                from shap_analyzer import create_shap_analyzer

                shap_path = get_run_output_dir("shap")
                os.makedirs(shap_path, exist_ok=True)
                aggregate_shap_analyzer = create_shap_analyzer(model, all_run_shap_feature_names or [])
                aggregate_shap_analyzer.shap_results = list(all_run_shap_results)
                aggregate_shap_analyzer.save_analysis_report(output_dir=shap_path, run="all_runs")
                aggregate_shap_analyzer.plot_shap_summary(
                    output_path=os.path.join(shap_path, "shap_summary_all_runs.png")
                )
                logger.info("Aggregated SHAP analysis saved successfully")
            except Exception as e:
                logger.warning(f"Aggregated SHAP analysis failed: {e}")
             
        # 姹囨€诲苟淇濆瓨娉ㄦ剰鍔涙満鍒跺拰闅愯棌鐘舵€佸垎鏋愮粨鏋?
        if args.model == "lstm" and config.mission == "classification":
            logger.info("Aggregating and saving interpretability analysis results...")
            
            # 鍒涘缓杈撳嚭鐩綍
            attention_path = get_run_output_dir("attention")
            shap_path = get_run_output_dir("shap")
            os.makedirs(attention_path, exist_ok=True)
            os.makedirs(shap_path, exist_ok=True)
            
            # 姹囨€绘敞鎰忓姏鍒嗘瀽缁撴灉
            if hasattr(model, '_attention_analyzers') and model._attention_analyzers:
                logger.info("Aggregating attention analysis across all folds...")
                
                # 浣跨敤妯″潡鍖栫殑缁熻鍔熻兘
                for i, analyzer in enumerate(model._attention_analyzers):
                    # Save per-fold attention report
                    analyzer.save_analysis_report(attention_path, run=run)
                    
                    if i == len(model._attention_analyzers) - 1:
                        analyzer.plot_attention_heatmap(attention_path)
                
                logger.info("Attention analysis aggregation completed successfully")
        if hasattr(model, '_hidden_state_analyzers') and model._hidden_state_analyzers:
            logger.info("Aggregating LSTM hidden state analysis across all folds...")
            
            hidden_state_path = get_run_output_dir("hidden_states")
            os.makedirs(hidden_state_path, exist_ok=True)
            
            # 浣跨敤妯″潡鍖栫殑缁熻鍔熻兘
            for i, analyzer in enumerate(model._hidden_state_analyzers):
                # Save per-fold hidden-state report
                analysis_results = analyzer.analyze_hidden_states()
                analyzer.save_analysis_report(analysis_results, hidden_state_path, run=run)                
                
                # 鍦ㄦ渶鍚庝竴涓猣old鏃朵繚瀛楲STM杈撳嚭
                if i == len(model._hidden_state_analyzers) - 1:
                    # 淇濆瓨LSTM杈撳嚭
                    saved_files = analyzer.output_manager.save_lstm_outputs_for_run()
                    if saved_files:
                        logger.info(f"Saved {len(saved_files)} LSTM output files for run {run}")
                    else:
                        logger.info("No LSTM outputs to save for this run")
                    
                    # 缁樺埗闅愯棌鐘舵€佹洸绾垮浘
                    plot_files = analyzer.plot_hidden_state_curves(hidden_state_path, max_samples=50)
                    if plot_files:
                        logger.info(f"Generated {len(plot_files)} hidden state visualization plots")
                    else:
                        logger.warning("No hidden state visualization plots generated")
            
            logger.info("LSTM hidden state analysis aggregation completed successfully")
        
        logger.info("Interpretability analysis aggregation completed successfully")
        
        # 鐢熸垚鍏ㄥ眬璁粌杩涘害鍥撅紙鍖呭惈鎹熷け鏇茬嚎銆佸噯纭巼銆佸涔犵巼绛夊畬鏁翠俊鎭級
        logger.info("Saving global training loss table...")
        global_visualizer.save_training_data(filename="global_training_loss_table.csv")
        if args.plot:
            logger.info("Generating global training comparison plots...")
            if args.smash:
                logger.info("Smash mode detected: generating final comparison plots only.")
                global_visualizer.plot_final_comparison()
            else:
                logger.info("Non-smash mode: generating per-fold + comparison plots.")
                global_visualizer.plot_training_progress()
                global_visualizer.plot_loss_curves()
        global_visualizer.print_summary()
        logger.info("Global training artifacts generated successfully.")
        
        # 淇濆瓨鎵€鏈変氦鍙夐獙璇佺殑棰勬祴缁撴灉鍒癊xcel鏂囦欢
        if config.mission == "classification" and 'all_fold_predictions' in locals():
            logger.info("Saving prediction results to Excel...")
            
            # Prepare sheet1: all predictions
            all_data_rows = []
            for record in all_fold_predictions:
                row = {
                    'Subject': record['subject'],
                    'Fold': record['fold'],
                    'True_Label': record['true_label'],
                    'Predicted_Label': record['predicted_label']
                }
                for i, prob in enumerate(record['probabilities']):
                    row[f'Prob_Class_{i}'] = prob
                all_data_rows.append(row)
            
            df_all = pd.DataFrame(all_data_rows)
            
            grouped = df_all.groupby('Subject').agg({
                'True_Label': 'first',  # 鐪熷疄鏍囩搴旇鏄竴鏍风殑
                'Predicted_Label': 'first',  # 浣跨敤绗竴涓娴嬫爣绛炬垨鍙互鑰冭檻鎶曠エ
                **{f'Prob_Class_{i}': 'mean' for i in range(len([col for col in df_all.columns if col.startswith('Prob_Class_')]))}
            }).reset_index()
            
            for subj in grouped['Subject']:
                subj_data = df_all[df_all['Subject'] == subj]
                # Determine final prediction by voting
                vote_counts = subj_data['Predicted_Label'].value_counts()
                final_pred_label = vote_counts.index[0]  # 鏈€澶氱エ鏁扮殑鏍囩
                grouped.loc[grouped['Subject'] == subj, 'Predicted_Label'] = final_pred_label
            
            # Generate Excel filename with timestamp
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            excel_filename = build_run_output_path("predictions", f"prediction_results_{args.model}_{args.wordvectors}_{timestamp}.xlsx")
            
            with pd.ExcelWriter(excel_filename, engine='openpyxl') as writer:
                df_all.to_excel(writer, sheet_name='All_Predictions', index=False)
                grouped.to_excel(writer, sheet_name='Average_Per_Subject', index=False)
            
            logger.info(f"Prediction results saved to {excel_filename}")
            diag_logger.info(f"PREDICTION_RESULTS_FILE {excel_filename}")
            if config.class_num == 2:
                try:
                    save_binary_classification_artifacts(df_all, args, timestamp)
                except Exception as e:
                    logger.error(f"Failed to save binary classification artifacts: {e}")
            
            
            if config.L2:
                logger.info("Generating correlation analysis and heatmap...")
                correlation_results = analyze_prediction_probability_correlations(
                    all_fold_predictions,
                    config,
                    args.model,
                    args.wordvectors,
                    timestamp,
                    output_dir=get_run_output_dir("analysis"),
                )
                logger.info("Correlation analysis completed successfully.")
                if NEW_PREDICTION_FEATURES_AVAILABLE:
                    try:
                        logger.info("Testing dual-level prediction functionality...")
                        # 鑾峰彇娴嬭瘯闆嗕笂鐨勫弻绾у埆棰勬祴缁撴灉
                        test_results = get_both_level_predictions(
                            model, 
                            test_dataset, 
                            device=device
                        )
                        
                        # 淇濆瓨鍙ュ瓙绾у埆棰勬祴缁撴灉
                        sentence_level_preds = test_results['sentence_level']
                        sentence_df = pd.DataFrame({
                            'subject': sentence_level_preds['subjects'],
                            'prediction': [str(pred) for pred in sentence_level_preds['predictions']],
                            'true_label': sentence_level_preds['true_labels'],
                            'prediction_type': [info['prediction_type'] for info in sentence_level_preds['info']],
                            'batch_idx': [info['batch_idx'] for info in sentence_level_preds['info']],
                            'sample_idx': [info['sample_idx_in_batch'] for info in sentence_level_preds['info']],
                            'text_id': [info.get('text_id', None) for info in sentence_level_preds['info']],
                            'sentence_id': [info.get('sentence_id', None) for info in sentence_level_preds['info']]
                        })
                        
                        sentence_filename = build_run_output_path("predictions", f"sentence_level_predictions_{args.model}_{args.wordvectors}_{timestamp}.xlsx")
                        sentence_df.to_excel(sentence_filename, index=False)
                        logger.info(f"Sentence-level predictions saved to {sentence_filename}")
                        diag_logger.info(f"SENTENCE_LEVEL_FILE {sentence_filename}")
                        
                        # Save subject-level prediction results for comparison
                        subject_level_preds = test_results['subject_level']
                        subject_df = pd.DataFrame({
                            'subject': subject_level_preds['subjects'],
                            'subject_prediction': [str(pred) for pred in subject_level_preds['predictions']],
                            'subject_predicted_class': subject_level_preds['predicted_classes'],
                            'subject_true_label': subject_level_preds['true_labels']
                        })
                        
                        subject_filename = build_run_output_path("predictions", f"subject_level_predictions_{args.model}_{args.wordvectors}_{timestamp}.xlsx")
                        subject_df.to_excel(subject_filename, index=False)
                        logger.info(f"Subject-level predictions saved to {subject_filename}")
                        diag_logger.info(f"SUBJECT_LEVEL_FILE {subject_filename}")
                        
                    except Exception as e:
                        logger.error(f"Error in dual-level prediction: {e}")
                        import traceback
                        logger.error(traceback.format_exc())
        
        sentence_pred_count = len(all_fold_sentence_predictions)
        subject_pred_count = len(all_fold_subject_predictions)
        if NEW_PREDICTION_FEATURES_AVAILABLE and all_fold_sentence_predictions and all_fold_subject_predictions:
            try:
                logger.info("Saving all cross-validation predictions...")
                
                # Save all sentence-level CV predictions
                all_sentence_df = pd.DataFrame(all_fold_sentence_predictions)
                all_sentence_filename = build_run_output_path("predictions", f"all_cv_sentence_predictions_{args.model}_{args.wordvectors}_{timestamp}.xlsx")
                all_sentence_df.to_excel(all_sentence_filename, index=False)
                logger.info(f"All sentence-level CV predictions saved to {all_sentence_filename}")
                diag_logger.info(f"ALL_CV_SENTENCE_FILE {all_sentence_filename}")
                
                # Save all subject-level CV predictions
                all_subject_df = pd.DataFrame(all_fold_subject_predictions)
                all_subject_filename = build_run_output_path("predictions", f"all_cv_subject_predictions_{args.model}_{args.wordvectors}_{timestamp}.xlsx")
                all_subject_df.to_excel(all_subject_filename, index=False)
                logger.info(f"All subject-level CV predictions saved to {all_subject_filename}")
                diag_logger.info(f"ALL_CV_SUBJECT_FILE {all_subject_filename}")
                
                # Create formatted summary table
                logger.info("Creating formatted summary table...")
                
                # 澶勭悊琚瘯绾у埆鐨勯娴嬬粨鏋滐紝杞崲涓烘墍闇€鏍煎紡
                formatted_subject_data = []
                for record in all_fold_subject_predictions:
                    fold = record['fold']
                    subject = record['subject']
                    true_label = record['true_label']
                    predicted_class = record['predicted_class']
                    
                    # 鍋囪棰勬祴鏄竴涓暟缁勶紝鍖呭惈鍚勭被鍒殑姒傜巼
                    prediction_array = np.array(record['prediction'])
                    
                    # 纭繚prediction_array鏄?缁寸殑
                    if prediction_array.ndim > 1:
                        prediction_array = prediction_array.flatten()
                    
                    # Extract class probabilities
                    prob_class_0 = prediction_array[0] if len(prediction_array) > 0 else 0
                    prob_class_1 = prediction_array[1] if len(prediction_array) > 1 else 0
                    
                    formatted_subject_data.append({
                        'Subject': subject,
                        'Fold': fold,
                        'True_Label': true_label,
                        'Predicted_Label': predicted_class,
                        'Prob_Class_0': prob_class_0,
                        'Prob_Class_1': prob_class_1
                    })
                
                # 鍒涘缓鏍煎紡鍖栧悗鐨凞ataFrame
                formatted_df = pd.DataFrame(formatted_subject_data)
                
                # Save formatted summary
                formatted_filename = build_run_output_path("predictions", f"formatted_cv_summary_{args.model}_{args.wordvectors}_{timestamp}.xlsx")
                formatted_df.to_excel(formatted_filename, index=False)
                logger.info(f"Formatted CV summary saved to {formatted_filename}")
                diag_logger.info(f"FORMATTED_CV_SUMMARY_FILE {formatted_filename}")
                
                # Create summary statistics
                logger.info("Creating summary statistics...")
                
                subject_summary = all_subject_df.groupby(['subject', 'fold']).agg({
                    'prediction': 'first',  # 琚瘯绾у埆宸茬粡鑱氬悎
                    'predicted_class': 'first',
                    'true_label': 'first'
                }).reset_index()
                
                # Save subject-level summary
                subject_summary_filename = build_run_output_path("predictions", f"cv_subject_summary_{args.model}_{args.wordvectors}_{timestamp}.xlsx")
                subject_summary.to_excel(subject_summary_filename, index=False)
                logger.info(f"Subject-level CV summary saved to {subject_summary_filename}")
                diag_logger.info(f"CV_SUBJECT_SUMMARY_FILE {subject_summary_filename}")
                
                # 瀵逛簬鍙ュ瓙绾у埆锛屽彲浠ヨ繘涓€姝ユ寜琚瘯-鏂囨湰绾у埆杩涜鑱氬悎
                all_sentence_df["prediction_confidence_1"] = all_sentence_df["prediction"].apply(_safe_positive_probability)
                sentence_summary = all_sentence_df.groupby(['subject', 'fold']).agg({
                    'prediction_confidence_1': ['mean', 'std'],
                    'true_label': 'first',
                    'prediction_type': 'first'
                }).reset_index()
                
                sentence_summary_filename = build_run_output_path("predictions", f"cv_sentence_summary_{args.model}_{args.wordvectors}_{timestamp}.xlsx")
                sentence_summary.to_excel(sentence_summary_filename, index=False)
                logger.info(f"Sentence-level CV summary saved to {sentence_summary_filename}")
                diag_logger.info(f"CV_SENTENCE_SUMMARY_FILE {sentence_summary_filename}")
                
            except Exception as e:
                logger.error(f"Error saving all CV predictions: {e}")
                import traceback
                logger.error(traceback.format_exc())
        else:
            logger.warning(
                f"Skipping all CV prediction export: "
                f"NEW_PREDICTION_FEATURES_AVAILABLE={NEW_PREDICTION_FEATURES_AVAILABLE}, "
                f"sentence_predictions={sentence_pred_count}, "
                f"subject_predictions={subject_pred_count}"
            )
        
        # 缁撴潫wandb杩愯
        summary_csv, summary_txt = _write_experiment_summary(summary_rows, args, config)
        if summary_csv:
            logger.info(f"Experiment summary CSV saved to {summary_csv}")
            logger.info(f"Experiment summary TXT saved to {summary_txt}")
            if diag_logger is not None:
                diag_logger.info(f"EXPERIMENT_SUMMARY_CSV {summary_csv}")
                diag_logger.info(f"EXPERIMENT_SUMMARY_TXT {summary_txt}")

        wandb_logger.finish()
        logger.info("Execution completed successfully.")
        if diag_logger is not None:
            diag_logger.info("RUN_END status=success")

        return 0
    except Exception as e:
        logger.exception("An error occurred during execution:")
        if diag_logger is not None:
            diag_logger.exception(f"RUN_END status=failed error={e}")


if __name__ == '__main__':
    raise SystemExit(main())







