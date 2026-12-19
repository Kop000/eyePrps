#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import random
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, auc, balanced_accuracy_score, f1_score, roc_auc_score, roc_curve
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception:
    plt = None

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset
except Exception:
    torch = None
    nn = None
    DataLoader = None
    Dataset = object

try:
    from lightgbm import LGBMClassifier
except Exception:
    LGBMClassifier = None

from logger_config import logger

DEFAULT_SEEDS = [42, 43, 44, 45, 46]
data = None
Config = None
_build_sequence_items = None
_fit_standardizer = None
_standardize_items = None
configure_sentence_sequence_features = None
sentence_sequence_collate = None


def load_sequence_tools():
    global data, Config
    if torch is None:
        raise ImportError("PyTorch is required for baseline reruns but is not installed")
    import data as data_module
    from constants import Config as ConfigClass
    from sentence_sequence_lstm import (
        _build_sequence_items,
        _fit_standardizer,
        _standardize_items,
        configure_sentence_sequence_features,
        sentence_sequence_collate,
    )

    data = data_module
    Config = ConfigClass
    return (
        _build_sequence_items,
        _fit_standardizer,
        _standardize_items,
        configure_sentence_sequence_features,
        sentence_sequence_collate,
    )


MAIN_MODEL_DIR = Path(
    "correct_analysis/results/l2_pro_relax/no-attention84/"
    "sentence_sequence_lstm_5fold_5seed_20260805_132240"
)
DEFAULT_OUT_PARENT = Path("correct_analysis/results/l2_pro_relax/no-attention84")
BASELINE_MODELS = ["svm", "mlp", "lightgbm", "cnn", "transformer"]


def resolve_main_model_dir(path: Path) -> Path:
    candidates = [
        path,
        Path("data/results") / path.name,
        Path("./data/results") / path.name,
        Path("correct_analysis/results/l2_pro_relax/no-attention84") / path.name,
    ]
    for candidate in candidates:
        if (candidate / "predictions").exists() and (candidate / "folds").exists():
            return candidate
    checked = "\n".join(str(candidate) for candidate in candidates)
    raise FileNotFoundError(
        "Could not locate main model directory with predictions/ and folds/. "
        f"Checked:\n{checked}"
    )


def make_output_root(parent: Path, timestamp: str = "") -> Path:
    timestamp = timestamp or datetime.now().strftime("%Y%m%d_%H%M%S")
    root = parent / f"downstream_rerun_{timestamp}"
    ensure_output_dirs(root)
    return root


def ensure_output_dirs(root: Path) -> Path:
    for name in [
        "scores",
        "baselines",
        "interpretation",
        "correlations",
        "fmri_events",
        "fmri_first_level",
        "fmri_group_level",
        "roi",
        "figures",
        "tables",
        "logs",
        "report",
    ]:
        (root / name).mkdir(parents=True, exist_ok=True)
    return root


def load_fold_manifest(path: Path) -> Dict[int, List[List[int]]]:
    manifest = pd.read_csv(path)
    folds_by_repeat: Dict[int, List[List[int]]] = {}
    for repeat, rep_df in manifest.groupby("repeat", sort=True):
        folds = []
        for fold in range(5):
            fold_subjects = (
                rep_df.loc[rep_df["fold"] == fold, "participant_id"]
                .astype(int)
                .tolist()
            )
            folds.append(fold_subjects)
        folds_by_repeat[int(repeat)] = folds
    return folds_by_repeat


def setup_config():
    if Config is None or data is None:
        raise RuntimeError("Project data/config modules are not loaded")
    config = Config()
    # Config is a singleton and data._clean_data later switches config.label to
    # config.langcol. Reset it here so the raw eye-tracking workbook is read
    # with columns that actually exist before the derived LHQ label is merged.
    config.label = "group1"
    config.rawlabel = "Reading&voc(GSRT Quotient)"
    config.langcol = "label_l2pro_relax"
    config.mission = "classification"
    config.class_num = 2
    config.test = False
    if configure_sentence_sequence_features is None:
        raise RuntimeError("sentence_sequence_lstm tools are not loaded")
    configure_sentence_sequence_features(config)
    data.config = config
    return config


def make_preprocessor(config: Config) -> data.EyetrackingDataPreprocessor:
    log_transform = lambda x: np.log(float(x)) if isinstance(x, (int, float)) and float(x) >= 1 else x
    preprocessing_steps = {feature: log_transform for feature in config.features}
    return data.EyetrackingDataPreprocessor(
        config.features,
        preprocessing=preprocessing_steps,
        word_vector_type=data.NoWordVectors,
        num_folds=5,
        test=config.test,
        run=0,
    )


def write_processing_scores(main_model_dir: Path, output_root: Path) -> Dict[str, str]:
    pred_dir = main_model_dir / "predictions"
    sentence = pd.read_csv(pred_dir / "sentence_oof_probabilities.csv")
    text = pd.read_csv(pred_dir / "text_oof_probabilities.csv")
    participant = pd.read_csv(pred_dir / "participant_oof_predictions_all_repeats.csv")

    per_repeat = sentence.rename(
        columns={
            "participant_id": "participant",
            "text_run": "text_run",
            "sentence_id": "sentence_id",
            "repetition": "repeat",
            "true_label": "true_participant_label",
            "prob_class_0": "class0_probability",
            "prob_class_1": "class1_probability",
        }
    )
    per_repeat = per_repeat[
        [
            "participant",
            "text_run",
            "sentence_id",
            "repeat",
            "seed",
            "fold",
            "true_participant_label",
            "class0_probability",
            "class1_probability",
        ]
    ]
    per_repeat_path = output_root / "scores" / "sentence_processing_score_per_repeat.csv"
    per_repeat.to_csv(per_repeat_path, index=False)

    key_cols = ["participant", "text_run", "sentence_id"]
    grouped = per_repeat.groupby(key_cols, sort=True)
    final_sentence = grouped.agg(
        true_participant_label=("true_participant_label", "first"),
        sentence_level_proficiency_related_processing_score=("class1_probability", "mean"),
        score_sd=("class1_probability", "std"),
        score_min=("class1_probability", "min"),
        score_max=("class1_probability", "max"),
        valid_repeat_count=("class1_probability", "count"),
        repeat_values=("repeat", lambda s: ",".join(map(str, sorted(set(s.astype(int)))))),
    ).reset_index()
    final_sentence["score_sd"] = final_sentence["score_sd"].fillna(0.0)
    final_sentence_path = output_root / "scores" / "sentence_processing_score_final.csv"
    final_sentence.to_csv(final_sentence_path, index=False)

    duplicate_counts = (
        per_repeat.groupby(key_cols + ["repeat"]).size().reset_index(name="n")
    )
    duplicates = duplicate_counts[duplicate_counts["n"] > 1]
    missing = final_sentence[final_sentence["valid_repeat_count"] != 5]
    duplicate_path = output_root / "scores" / "sentence_processing_score_duplicate_keys.csv"
    missing_path = output_root / "scores" / "sentence_processing_score_missing_repeats.csv"
    duplicates.to_csv(duplicate_path, index=False)
    missing.to_csv(missing_path, index=False)

    text_path = output_root / "scores" / "text_oof_scores_from_main_model.csv"
    participant_path = output_root / "scores" / "participant_oof_scores_from_main_model.csv"
    participant_mean_path = output_root / "scores" / "participant_processing_score_mean_across_repeats.csv"
    text.to_csv(text_path, index=False)
    participant.to_csv(participant_path, index=False)
    participant_mean = participant.groupby("participant_id", sort=True).agg(
        true_label=("true_label", "first"),
        participant_processing_score=("prob_class_1", "mean"),
        score_sd=("prob_class_1", "std"),
        valid_repeat_count=("prob_class_1", "count"),
        mean_n_texts=("n_texts", "mean"),
    ).reset_index()
    participant_mean.to_csv(participant_mean_path, index=False)

    report_path = output_root / "report" / "processing_score_report.md"
    report_path.write_text(
        "\n".join(
            [
                "# Processing Score Export Report",
                "",
                f"Main model directory: `{main_model_dir}`",
                "",
                "Formal score name: sentence-level proficiency-related processing score",
                "",
                "Definition: the mean out-of-sample higher-proficiency probability across the five cross-validation repetitions, derived from the eye-movement sequence observed up to the current sentence.",
                "",
                f"Per-repeat sentence rows: {len(per_repeat)}",
                f"Final sentence-score rows: {len(final_sentence)}",
                f"Keys with valid_repeat_count != 5: {len(missing)}",
                f"Duplicate participant x text x sentence x repeat keys: {len(duplicates)}",
                f"Text-level OOF rows: {len(text)}",
                f"Participant-level OOF rows: {len(participant)}",
                "",
                "Output files:",
                f"- `{per_repeat_path}`",
                f"- `{final_sentence_path}`",
                f"- `{missing_path}`",
                f"- `{duplicate_path}`",
                f"- `{text_path}`",
                f"- `{participant_path}`",
                f"- `{participant_mean_path}`",
            ]
        ),
        encoding="utf-8",
    )
    return {
        "per_repeat_sentence": str(per_repeat_path),
        "final_sentence": str(final_sentence_path),
        "missing_repeats": str(missing_path),
        "duplicates": str(duplicate_path),
        "text": str(text_path),
        "participant": str(participant_path),
        "participant_mean": str(participant_mean_path),
        "report": str(report_path),
    }


if torch is not None:
    class SequenceDataset(Dataset):
        def __init__(self, items: Sequence["SequenceItem"]):
            self.items = list(items)

        def __len__(self):
            return len(self.items)

        def __getitem__(self, idx):
            return self.items[idx]


    class SentenceCNN(nn.Module):
        def __init__(self, input_size: int, hidden: int = 32):
            super().__init__()
            self.conv = nn.Conv1d(input_size, hidden, kernel_size=3, padding=1)
            self.dropout = nn.Dropout(0.2)
            self.classifier = nn.Linear(hidden, 2)

        def forward(self, X, mask):
            z = X.transpose(1, 2)
            z = torch.relu(self.conv(z)).transpose(1, 2)
            logits = self.classifier(self.dropout(z))
            pooled = masked_mean(logits, mask)
            return logits, pooled


    class SentenceTransformer(nn.Module):
        def __init__(self, input_size: int, hidden: int = 32):
            super().__init__()
            self.input = nn.Linear(input_size, hidden)
            layer = nn.TransformerEncoderLayer(
                d_model=hidden,
                nhead=4,
                dim_feedforward=64,
                dropout=0.2,
                batch_first=True,
            )
            self.encoder = nn.TransformerEncoder(layer, num_layers=1)
            self.classifier = nn.Linear(hidden, 2)

        def forward(self, X, mask):
            z = self.input(X)
            z = self.encoder(z, src_key_padding_mask=~mask)
            logits = self.classifier(z)
            pooled = masked_mean(logits, mask)
            return logits, pooled
else:
    SequenceDataset = None
    SentenceCNN = None
    SentenceTransformer = None


def masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask_f = mask.unsqueeze(-1).to(values.dtype)
    return (values * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)


def train_torch_model(model_name, train_items, val_items, input_size, seed, device, epochs=50):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if model_name == "cnn":
        model = SentenceCNN(input_size).to(device)
    elif model_name == "transformer":
        model = SentenceTransformer(input_size).to(device)
    else:
        raise ValueError(model_name)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001, weight_decay=1e-5)
    loss_fn = nn.CrossEntropyLoss()
    train_loader = DataLoader(SequenceDataset(train_items), batch_size=8, shuffle=True, collate_fn=sentence_sequence_collate)
    val_loader = DataLoader(SequenceDataset(val_items), batch_size=8, shuffle=False, collate_fn=sentence_sequence_collate)
    best_state = None
    best_val = math.inf
    for _ in range(epochs):
        model.train()
        for X, mask, y, *_ in train_loader:
            X, mask, y = X.to(device), mask.to(device), y.to(device)
            _, pooled = model(X, mask)
            loss = loss_fn(pooled, y)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
        val_losses = []
        model.eval()
        with torch.no_grad():
            for X, mask, y, *_ in val_loader:
                X, mask, y = X.to(device), mask.to(device), y.to(device)
                _, pooled = model(X, mask)
                val_losses.append(float(loss_fn(pooled, y).detach().cpu()))
        mean_val = float(np.mean(val_losses)) if val_losses else math.inf
        if mean_val < best_val:
            best_val = mean_val
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def predict_torch_texts(model, items, repeat, seed, fold, device):
    loader = DataLoader(SequenceDataset(items), batch_size=8, shuffle=False, collate_fn=sentence_sequence_collate)
    rows = []
    model.eval()
    with torch.no_grad():
        for X, mask, y, subjects, text_ids, _ in loader:
            X, mask = X.to(device), mask.to(device)
            _, pooled = model(X, mask)
            probs = torch.softmax(pooled, dim=1).cpu().numpy()
            for i in range(len(y)):
                rows.append(
                    {
                        "repeat": repeat,
                        "seed": seed,
                        "fold": fold,
                        "participant_id": int(subjects[i]),
                        "text_run": int(text_ids[i]),
                        "true_label": int(y[i]),
                        "prob_class_0": float(probs[i, 0]),
                        "prob_class_1": float(probs[i, 1]),
                    }
                )
    return rows


def item_text_features(items: Sequence[SequenceItem]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    X = np.vstack([item.X.mean(dim=0).numpy() for item in items])
    y = np.asarray([item.y for item in items], dtype=int)
    subjects = np.asarray([item.subject for item in items], dtype=int)
    texts = np.asarray([item.text_id for item in items], dtype=int)
    return X, y, subjects, texts


def train_sklearn_model(model_name, X_train, y_train, X_val, y_val, seed):
    if model_name == "svm":
        candidates = [0.1, 1.0, 10.0]
        best = None
        for C in candidates:
            clf = SVC(kernel="linear", C=C, probability=True, random_state=seed)
            clf.fit(X_train, y_train)
            score = balanced_accuracy_score(y_val, clf.predict(X_val))
            if best is None or score > best[0]:
                best = (score, clf, {"C": C})
        return best[1], best[2]
    if model_name == "mlp":
        candidates = [(32,), (64,), (64, 32)]
        best = None
        for hidden in candidates:
            clf = MLPClassifier(
                hidden_layer_sizes=hidden,
                alpha=1e-4,
                learning_rate_init=1e-4,
                max_iter=500,
                random_state=seed,
            )
            clf.fit(X_train, y_train)
            score = balanced_accuracy_score(y_val, clf.predict(X_val))
            if best is None or score > best[0]:
                best = (score, clf, {"hidden_layer_sizes": hidden})
        return best[1], best[2]
    if model_name == "lightgbm":
        if LGBMClassifier is None:
            raise ImportError("lightgbm is not installed")
        candidates = [
            {"num_leaves": 7, "learning_rate": 0.03},
            {"num_leaves": 15, "learning_rate": 0.03},
            {"num_leaves": 15, "learning_rate": 0.1},
        ]
        best = None
        for params in candidates:
            clf = LGBMClassifier(
                n_estimators=100,
                random_state=seed,
                verbose=-1,
                **params,
            )
            clf.fit(X_train, y_train)
            score = balanced_accuracy_score(y_val, clf.predict(X_val))
            if best is None or score > best[0]:
                best = (score, clf, params)
        return best[1], best[2]
    raise ValueError(model_name)


def participant_predictions_from_text_rows(rows: List[dict], model_name: str) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    out_rows = []
    for (repeat, seed, participant), group in df.groupby(["repeat", "seed", "participant_id"], sort=True):
        probs = group[["prob_class_0", "prob_class_1"]].to_numpy(dtype=float).mean(axis=0)
        pred = int(np.argmax(probs))
        labels = group["true_label"].astype(int).unique()
        if len(labels) != 1:
            raise ValueError(f"Participant {participant} has inconsistent labels: {labels}")
        out_rows.append(
            {
                "model": model_name,
                "repeat": int(repeat),
                "seed": int(seed),
                "participant_id": int(participant),
                "true_label": int(labels[0]),
                "n_texts": int(group["text_run"].nunique()),
                "prob_class_0": float(probs[0]),
                "prob_class_1": float(probs[1]),
                "predicted_label": pred,
            }
        )
    return pd.DataFrame(out_rows)


def repeat_metrics(participants: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (model, repeat, seed), group in participants.groupby(["model", "repeat", "seed"], sort=True):
        y_true = group["true_label"].to_numpy(dtype=int)
        y_prob = group["prob_class_1"].to_numpy(dtype=float)
        y_pred = group["predicted_label"].to_numpy(dtype=int)
        rows.append(
            {
                "model": model,
                "repeat": int(repeat),
                "seed": int(seed),
                "auc": float(roc_auc_score(y_true, y_prob)),
                "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
                "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
                "accuracy": float(accuracy_score(y_true, y_pred)),
                "n_participants": int(len(group)),
            }
        )
    return pd.DataFrame(rows)


def count_trainable_parameters(model_name: str, model=None) -> str:
    if model is None:
        return "NA"
    return str(sum(p.numel() for p in model.parameters() if p.requires_grad))


def run_baseline_model(model_name: str, main_model_dir: Path, output_root: Path, max_epochs: int):
    global _build_sequence_items, _fit_standardizer, _standardize_items
    global configure_sentence_sequence_features, sentence_sequence_collate
    (
        _build_sequence_items,
        _fit_standardizer,
        _standardize_items,
        configure_sentence_sequence_features,
        sentence_sequence_collate,
    ) = load_sequence_tools()
    config = setup_config()
    preprocessor = make_preprocessor(config)
    folds_by_repeat = load_fold_manifest(main_model_dir / "folds" / "sentence_sequence_repeated_5fold_assignments.csv")
    seeds = {idx: seed for idx, seed in enumerate(DEFAULT_SEEDS, start=1)}
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    all_text_rows = []
    all_best_params = []
    trainable_parameters = "NA"

    for repeat, folds in sorted(folds_by_repeat.items()):
        seed = seeds.get(repeat, DEFAULT_SEEDS[repeat - 1])
        for test_fold in range(5):
            val_fold = (test_fold + 1) % 5
            train_folds = [f for f in range(5) if f not in {test_fold, val_fold}]
            preprocessor._folds = folds
            preprocessor._outlier_bounds_cache = {}
            preprocessor._active_outlier_reference_folds = None
            preprocessor.set_outlier_reference_folds(train_folds)
            train_raw = _build_sequence_items(preprocessor, train_folds, config.label)
            val_raw = _build_sequence_items(preprocessor, [val_fold], config.label)
            test_raw = _build_sequence_items(preprocessor, [test_fold], config.label)
            mean, sd = _fit_standardizer(train_raw)
            train_items = _standardize_items(train_raw, mean, sd)
            val_items = _standardize_items(val_raw, mean, sd)
            test_items = _standardize_items(test_raw, mean, sd)

            if model_name in {"cnn", "transformer"}:
                input_size = train_items[0].X.size(1)
                model = train_torch_model(model_name, train_items, val_items, input_size, seed, device, epochs=max_epochs)
                trainable_parameters = count_trainable_parameters(model_name, model)
                all_text_rows.extend(predict_torch_texts(model, test_items, repeat, seed, test_fold, device))
                all_best_params.append({"model": model_name, "repeat": repeat, "test_fold": test_fold, "params": "fixed"})
            else:
                X_train, y_train, _, _ = item_text_features(train_items)
                X_val, y_val, _, _ = item_text_features(val_items)
                X_test, y_test, subjects, texts = item_text_features(test_items)
                clf, best_params = train_sklearn_model(model_name, X_train, y_train, X_val, y_val, seed)
                probs = clf.predict_proba(X_test)
                for i in range(len(y_test)):
                    all_text_rows.append(
                        {
                            "repeat": repeat,
                            "seed": seed,
                            "fold": test_fold,
                            "participant_id": int(subjects[i]),
                            "text_run": int(texts[i]),
                            "true_label": int(y_test[i]),
                            "prob_class_0": float(probs[i, 0]),
                            "prob_class_1": float(probs[i, 1]),
                        }
                    )
                all_best_params.append({"model": model_name, "repeat": repeat, "test_fold": test_fold, "params": json.dumps(best_params)})

    model_dir = output_root / "baselines" / model_name
    model_dir.mkdir(parents=True, exist_ok=True)
    text_df = pd.DataFrame(all_text_rows)
    participants = participant_predictions_from_text_rows(all_text_rows, model_name)
    metrics = repeat_metrics(participants)
    summary = metrics[["auc", "balanced_accuracy", "macro_f1", "accuracy"]].agg(["mean", "std"]).T.reset_index()
    summary.columns = ["metric", "mean", "sd"]
    summary["model"] = model_name
    summary["trainable_parameters"] = trainable_parameters
    text_df.insert(0, "model", model_name)
    text_df.to_csv(model_dir / "text_oof_probabilities.csv", index=False)
    participants.to_csv(model_dir / "participant_oof_predictions.csv", index=False)
    metrics.to_csv(model_dir / "metrics_by_repeat.csv", index=False)
    summary.to_csv(model_dir / "metrics_summary.csv", index=False)
    pd.DataFrame(all_best_params).to_csv(model_dir / "best_params_by_fold.csv", index=False)
    return metrics, summary


def combine_baseline_tables(output_root: Path):
    summaries = []
    for model in BASELINE_MODELS:
        path = output_root / "baselines" / model / "metrics_summary.csv"
        if path.exists():
            summaries.append(pd.read_csv(path))
    if not summaries:
        return None
    long_df = pd.concat(summaries, ignore_index=True)
    rows = []
    for model, group in long_df.groupby("model", sort=False):
        row = {"Model": model}
        for metric in ["auc", "balanced_accuracy", "macro_f1", "accuracy"]:
            hit = group[group["metric"] == metric]
            if hit.empty:
                row[metric] = ""
            else:
                mean = float(hit["mean"].iloc[0])
                sd = float(hit["sd"].iloc[0])
                row[metric] = f"{mean:.3f} +/- {sd:.3f}"
        params = group["trainable_parameters"].dropna().astype(str)
        row["Trainable parameters"] = params.iloc[0] if len(params) else "NA"
        rows.append(row)
    table = pd.DataFrame(rows)
    path = output_root / "tables" / "baseline_model_performance_repeated_5fold.csv"
    table.to_csv(path, index=False)
    return path


def plot_baseline_figures(output_root: Path):
    if plt is None:
        logger.warning("matplotlib is not available; baseline figures were not generated")
        return {}

    figure_dir = output_root / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    model_frames = []
    summary_frames = []
    for model in BASELINE_MODELS:
        pred_path = output_root / "baselines" / model / "participant_oof_predictions.csv"
        summary_path = output_root / "baselines" / model / "metrics_summary.csv"
        if pred_path.exists():
            frame = pd.read_csv(pred_path)
            if not frame.empty:
                frame["model"] = model
                model_frames.append(frame)
        if summary_path.exists():
            summary = pd.read_csv(summary_path)
            if not summary.empty:
                summary_frames.append(summary)

    if not model_frames:
        logger.warning("No baseline participant predictions found; baseline ROC figures were not generated")
        return {}

    all_pred = pd.concat(model_frames, ignore_index=True)
    all_pred.to_csv(output_root / "tables" / "baseline_participant_oof_predictions_all_models.csv", index=False)

    single_paths = {}
    overlay_rows = []
    for model, group in all_pred.groupby("model", sort=False):
        fig, ax = plt.subplots(figsize=(4.8, 4.4))
        repeat_aucs = []
        mean_fpr = np.linspace(0.0, 1.0, 101)
        interp_tprs = []
        for (repeat, seed), repeat_group in group.groupby(["repeat", "seed"], sort=True):
            y_true = repeat_group["true_label"].astype(int).to_numpy()
            y_prob = repeat_group["prob_class_1"].astype(float).to_numpy()
            if len(np.unique(y_true)) < 2:
                continue
            fpr, tpr, _ = roc_curve(y_true, y_prob)
            repeat_auc = auc(fpr, tpr)
            repeat_aucs.append(repeat_auc)
            interp_tpr = np.interp(mean_fpr, fpr, tpr)
            interp_tpr[0] = 0.0
            interp_tprs.append(interp_tpr)
            ax.plot(fpr, tpr, lw=1.0, alpha=0.28, label=f"Repeat {int(repeat)} AUC={repeat_auc:.2f}")
        if interp_tprs:
            mean_tpr = np.mean(interp_tprs, axis=0)
            mean_tpr[-1] = 1.0
            sd_tpr = np.std(interp_tprs, axis=0)
            mean_auc = auc(mean_fpr, mean_tpr)
            ax.plot(mean_fpr, mean_tpr, color="#1f4aff", lw=2.2, label=f"Mean ROC AUC={mean_auc:.2f}")
            ax.fill_between(
                mean_fpr,
                np.maximum(mean_tpr - sd_tpr, 0),
                np.minimum(mean_tpr + sd_tpr, 1),
                color="#1f4aff",
                alpha=0.12,
                label="+/- 1 SD",
            )
            overlay_rows.append({"model": model, "mean_fpr": mean_fpr, "mean_tpr": mean_tpr, "mean_auc": mean_auc})
        ax.plot([0, 1], [0, 1], "--", color="#c33", lw=1.2, label="Chance")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title(f"{model.upper()} ROC")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.legend(loc="lower right", fontsize=7, frameon=True)
        fig.tight_layout()
        png_path = figure_dir / f"baseline_{model}_roc_by_repeat.png"
        pdf_path = figure_dir / f"baseline_{model}_roc_by_repeat.pdf"
        fig.savefig(png_path, dpi=300)
        fig.savefig(pdf_path)
        plt.close(fig)
        single_paths[f"{model}_roc_png"] = str(png_path)
        single_paths[f"{model}_roc_pdf"] = str(pdf_path)

    fig, ax = plt.subplots(figsize=(5.2, 4.5))
    palette = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf"]
    for idx, row in enumerate(overlay_rows):
        ax.plot(
            row["mean_fpr"],
            row["mean_tpr"],
            lw=2.0,
            color=palette[idx % len(palette)],
            label=f"{row['model'].upper()} AUC={row['mean_auc']:.2f}",
        )
    ax.plot([0, 1], [0, 1], "--", color="#777", lw=1.1, label="Chance")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Baseline Model ROC Comparison")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.legend(loc="lower right", fontsize=8, frameon=True)
    fig.tight_layout()
    overlay_png = figure_dir / "baseline_model_roc_comparison_mean_by_repeat.png"
    overlay_pdf = figure_dir / "baseline_model_roc_comparison_mean_by_repeat.pdf"
    fig.savefig(overlay_png, dpi=300)
    fig.savefig(overlay_pdf)
    plt.close(fig)

    auc_paths = {}
    if summary_frames:
        long_df = pd.concat(summary_frames, ignore_index=True)
        auc_df = long_df[long_df["metric"] == "auc"].copy()
        if not auc_df.empty:
            auc_df["model"] = pd.Categorical(auc_df["model"], categories=BASELINE_MODELS, ordered=True)
            auc_df = auc_df.sort_values("model")
            fig, ax = plt.subplots(figsize=(5.3, 3.4))
            x = np.arange(len(auc_df))
            ax.bar(x, auc_df["mean"].astype(float), yerr=auc_df["sd"].astype(float), capsize=4, color="#4c78a8", alpha=0.86)
            ax.axhline(0.5, color="#777", linestyle="--", lw=1.0)
            ax.set_xticks(x)
            ax.set_xticklabels([str(m).upper() for m in auc_df["model"]], rotation=25, ha="right")
            ax.set_ylabel("ROC-AUC")
            ax.set_ylim(0.45, min(1.0, max(0.85, float(auc_df["mean"].max()) + float(auc_df["sd"].max()) + 0.06)))
            ax.set_title("Baseline Model AUC")
            fig.tight_layout()
            auc_png = figure_dir / "baseline_model_auc_comparison.png"
            auc_pdf = figure_dir / "baseline_model_auc_comparison.pdf"
            fig.savefig(auc_png, dpi=300)
            fig.savefig(auc_pdf)
            plt.close(fig)
            auc_paths = {"auc_comparison_png": str(auc_png), "auc_comparison_pdf": str(auc_pdf)}

    paths = {
        **single_paths,
        "roc_comparison_png": str(overlay_png),
        "roc_comparison_pdf": str(overlay_pdf),
        **auc_paths,
    }
    with open(figure_dir / "baseline_figure_paths.json", "w", encoding="utf-8") as f:
        json.dump(paths, f, indent=2)
    return paths


def main():
    parser = argparse.ArgumentParser(description="Sentence-sequence downstream rerun utilities")
    parser.add_argument("--main-model-dir", type=Path, default=MAIN_MODEL_DIR)
    parser.add_argument("--output-parent", type=Path, default=DEFAULT_OUT_PARENT)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--timestamp", type=str, default="")
    parser.add_argument("--task", choices=["scores", "baseline", "all-baselines", "combine-baselines"], required=True)
    parser.add_argument("--baseline-model", choices=BASELINE_MODELS, default="svm")
    parser.add_argument("--max-epochs", type=int, default=50)
    args = parser.parse_args()

    main_model_dir = resolve_main_model_dir(args.main_model_dir)
    output_root = args.output_root or make_output_root(args.output_parent, args.timestamp)
    ensure_output_dirs(output_root)

    if args.task == "scores":
        paths = write_processing_scores(main_model_dir, output_root)
        print(json.dumps(paths, indent=2))
    elif args.task == "baseline":
        metrics, summary = run_baseline_model(args.baseline_model, main_model_dir, output_root, args.max_epochs)
        print(metrics.to_csv(index=False))
        print(summary.to_csv(index=False))
    elif args.task == "all-baselines":
        for model in BASELINE_MODELS:
            run_baseline_model(model, main_model_dir, output_root, args.max_epochs)
        path = combine_baseline_tables(output_root)
        print(path)
        print(json.dumps(plot_baseline_figures(output_root), indent=2))
    elif args.task == "combine-baselines":
        print(combine_baseline_tables(output_root))
        print(json.dumps(plot_baseline_figures(output_root), indent=2))


if __name__ == "__main__":
    main()
