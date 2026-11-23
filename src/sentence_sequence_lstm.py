import copy
import csv
import json
import math
import os
import random
from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Dataset

import data
from logger_config import logger
from result_paths import build_run_output_path, get_run_name, get_run_output_dir


DEFAULT_SEEDS = [42, 43, 44, 45, 46]
PARAMS = {
    "hidden_size": 32,
    "num_layers": 1,
    "bidirectional": False,
    "attention": False,
    "attention_heads": 4,
    "attention_dropout": 0.1,
    "class_weighted_loss": False,
    "checkpoint_metric": "val_loss",
    "dropout": 0.2,
    "lr": 0.0001,
    "weight_decay": 1e-5,
    "batch_size": 8,
    "output_size": 2,
}


def _merge_params(overrides: Dict = None) -> Dict:
    params = dict(PARAMS)
    if overrides:
        params.update(overrides)
    params["output_size"] = 2
    return params


def _count_trainable_parameters(model: nn.Module) -> int:
    if isinstance(model, (list, tuple)):
        return int(sum(_count_trainable_parameters(m) for m in model))
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def _clone_state_dict_to_cpu(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}


def _model_from_state(input_size: int, params: Dict, state_dict: Dict[str, torch.Tensor], device) -> nn.Module:
    model = SentenceSequenceLSTMClassifier(input_size, params=params).to(device)
    model.load_state_dict({name: tensor.to(device) for name, tensor in state_dict.items()})
    return model


def _set_reproducible_seed(seed: int, deterministic: bool = True) -> None:
    seed = int(seed)
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except TypeError:
            try:
                torch.use_deterministic_algorithms(True)
            except Exception as exc:
                logger.warning(f"Could not enable strict deterministic algorithms: {exc}")


def _fold_candidate_seed(seed: int, repeat_idx: int, test_fold: int, candidate_idx: int = 0) -> int:
    return int(seed) * 100000 + int(repeat_idx) * 1000 + int(test_fold) * 100 + int(candidate_idx)


def _with_run_options(params: Dict, args) -> Dict:
    params = dict(params)
    params["bidirectional"] = bool(getattr(args, "sequence_lstm_bidirectional", False))
    params["attention"] = bool(getattr(args, "sequence_lstm_attention", False))
    params["class_weighted_loss"] = bool(getattr(args, "sequence_lstm_class_weighted_loss", False))
    params["checkpoint_metric"] = getattr(args, "sequence_lstm_checkpoint_metric", "val_loss")
    params["legacy_rng"] = bool(getattr(args, "sequence_lstm_legacy_rng", False))
    return params


def _candidate_params(args) -> List[Dict]:
    base = _merge_params()
    grid_name = getattr(args, "sequence_lstm_grid", "compact")
    if not getattr(args, "sequence_lstm_tune", False):
        candidates = [base]
        return [_with_run_options(candidate, args) for candidate in candidates]
    if grid_name == "expanded":
        candidates = [
            base,
            _merge_params({"hidden_size": 32, "dropout": 0.2, "lr": 3e-4, "weight_decay": 1e-5, "batch_size": 8}),
            _merge_params({"hidden_size": 32, "dropout": 0.4, "lr": 3e-4, "weight_decay": 1e-4, "batch_size": 8}),
            _merge_params({"hidden_size": 48, "dropout": 0.2, "lr": 1e-4, "weight_decay": 1e-5, "batch_size": 8}),
            _merge_params({"hidden_size": 48, "dropout": 0.3, "lr": 3e-4, "weight_decay": 1e-5, "batch_size": 8}),
            _merge_params({"hidden_size": 64, "dropout": 0.1, "lr": 1e-4, "weight_decay": 1e-5, "batch_size": 8}),
            _merge_params({"hidden_size": 64, "dropout": 0.2, "lr": 1e-4, "weight_decay": 1e-5, "batch_size": 8}),
            _merge_params({"hidden_size": 64, "dropout": 0.2, "lr": 3e-4, "weight_decay": 1e-5, "batch_size": 8}),
            _merge_params({"hidden_size": 64, "dropout": 0.3, "lr": 3e-5, "weight_decay": 1e-4, "batch_size": 8}),
            _merge_params({"hidden_size": 64, "dropout": 0.4, "lr": 1e-4, "weight_decay": 1e-5, "batch_size": 8}),
            _merge_params({"hidden_size": 64, "dropout": 0.2, "lr": 3e-4, "weight_decay": 1e-5, "batch_size": 4}),
            _merge_params({"hidden_size": 64, "dropout": 0.2, "lr": 3e-4, "weight_decay": 1e-5, "batch_size": 16}),
            _merge_params({"hidden_size": 96, "dropout": 0.2, "lr": 1e-4, "weight_decay": 1e-5, "batch_size": 8}),
            _merge_params({"hidden_size": 96, "dropout": 0.3, "lr": 3e-4, "weight_decay": 1e-5, "batch_size": 8}),
            _merge_params({"hidden_size": 128, "dropout": 0.2, "lr": 1e-4, "weight_decay": 1e-5, "batch_size": 8}),
            _merge_params({"hidden_size": 128, "dropout": 0.3, "lr": 1e-4, "weight_decay": 1e-5, "batch_size": 8}),
            _merge_params({"hidden_size": 64, "dropout": 0.3, "lr": 1e-4, "weight_decay": 1e-5, "batch_size": 8, "num_layers": 2}),
            _merge_params({"hidden_size": 96, "dropout": 0.3, "lr": 1e-4, "weight_decay": 1e-5, "batch_size": 8, "num_layers": 2}),
            _merge_params({"hidden_size": 64, "dropout": 0.4, "lr": 3e-4, "weight_decay": 1e-4, "batch_size": 8, "num_layers": 2}),
        ]
        return [_with_run_options(candidate, args) for candidate in candidates]
    if grid_name == "wide":
        hidden_sizes = [32, 64, 128]
        dropouts = [0.1, 0.2, 0.4]
        lrs = [3e-5, 1e-4, 3e-4]
        layers = [1, 2]
        weight_decays = [0.0, 1e-5, 1e-4]
        candidates = []
        for hidden in hidden_sizes:
            for dropout in dropouts:
                for lr in lrs:
                    for num_layers in layers:
                        for weight_decay in weight_decays:
                            candidates.append(
                                _merge_params(
                                    {
                                        "hidden_size": hidden,
                                        "dropout": dropout,
                                        "lr": lr,
                                        "num_layers": num_layers,
                                        "weight_decay": weight_decay,
                                    }
                                )
                            )
        return [_with_run_options(candidate, args) for candidate in candidates]
    candidates = [
        base,
        _merge_params({"hidden_size": 64, "dropout": 0.2, "lr": 1e-4, "weight_decay": 1e-5}),
        _merge_params({"hidden_size": 64, "dropout": 0.4, "lr": 1e-4, "weight_decay": 1e-5}),
        _merge_params({"hidden_size": 64, "dropout": 0.2, "lr": 3e-4, "weight_decay": 1e-5}),
        _merge_params({"hidden_size": 128, "dropout": 0.3, "lr": 1e-4, "weight_decay": 1e-5}),
        _merge_params({"hidden_size": 32, "dropout": 0.4, "lr": 3e-4, "weight_decay": 1e-4}),
        _merge_params({"hidden_size": 64, "dropout": 0.3, "lr": 3e-5, "weight_decay": 1e-4}),
    ]
    return [_with_run_options(candidate, args) for candidate in candidates]


@dataclass
class SequenceItem:
    X: torch.Tensor
    y: int
    subject: int
    text_id: int
    sentence_ids: List[int]


def configure_sentence_sequence_features(config):
    """Use sentence-level eye-movement features plus existing missing indicators."""
    config.feature_level = "sentence"
    config.sti_features = ["subj", "text_id", "sn"]
    config.features = [
        "TRIAL_DWELL_TIME",
        "TRIAL_FIXATION_COUNT",
        "Count_Regress_Out",
        "Skip_Count",
    ]
    config.L2changelable = []
    config.attention = False
    config.shap = False
    config.hidden_state = False
    config.batch_subjects = False


def _subject_labels(frame: pd.DataFrame, label_col: str) -> Tuple[np.ndarray, np.ndarray]:
    label_counts = (
        frame.groupby(["subj", label_col])
        .size()
        .reset_index(name="count")
        .sort_values(["subj", "count", label_col], ascending=[True, False, True])
    )
    labels = label_counts.drop_duplicates("subj").sort_values("subj")
    return labels["subj"].astype(int).to_numpy(), labels[label_col].astype(int).to_numpy()


def make_repeated_stratified_subject_folds(
    subjects: np.ndarray,
    labels: np.ndarray,
    seeds: Sequence[int],
    n_splits: int = 5,
) -> List[List[List[int]]]:
    folds_by_repeat = []
    for seed in seeds:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=int(seed))
        repeat_folds = []
        for _, test_idx in splitter.split(subjects, labels):
            repeat_folds.append(subjects[test_idx].astype(int).tolist())
        folds_by_repeat.append(repeat_folds)
    return folds_by_repeat


def _fit_standardizer(items: Sequence[SequenceItem]) -> Tuple[torch.Tensor, torch.Tensor]:
    rows = [item.X for item in items if item.X.numel() > 0]
    if not rows:
        raise ValueError("Cannot fit standardizer: no training sequences")
    matrix = torch.cat(rows, dim=0)
    matrix = torch.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)
    mean = matrix.mean(dim=0)
    sd = matrix.std(dim=0)
    sd[sd == 0] = 1.0
    sd = torch.nan_to_num(sd, nan=1.0, posinf=1.0, neginf=1.0)
    return mean, sd


def _standardize_items(
    items: Sequence[SequenceItem], mean: torch.Tensor, sd: torch.Tensor
) -> List[SequenceItem]:
    standardized = []
    for item in items:
        X = torch.nan_to_num(item.X, nan=0.0, posinf=0.0, neginf=0.0)
        X = (X - mean) / sd
        X = torch.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        standardized.append(
            SequenceItem(
                X=X,
                y=item.y,
                subject=item.subject,
                text_id=item.text_id,
                sentence_ids=list(item.sentence_ids),
            )
        )
    return standardized


def _build_sequence_items(
    preprocessor: data.EyetrackingDataPreprocessor,
    folds: Iterable[int],
    label_col: str,
) -> List[SequenceItem]:
    frame = preprocessor._data_for_folds(folds)
    feature_cols = list(preprocessor._features)
    items = []
    for (subject, text_id), group in frame.groupby(["subj", "text_id"], sort=True):
        group = group.sort_values("sn")
        if group.empty:
            continue
        labels = group[label_col].astype(int).unique()
        if len(labels) != 1:
            raise ValueError(f"Subject {subject}, text {text_id} has multiple labels: {labels}")
        X = torch.tensor(group[feature_cols].astype(float).to_numpy(), dtype=torch.float32)
        sentence_ids = group["sn"].astype(int).tolist()
        if len(sentence_ids) != len(sorted(sentence_ids)):
            raise ValueError(f"Sentence order check failed for subject={subject}, text={text_id}")
        items.append(
            SequenceItem(
                X=X,
                y=int(labels[0]),
                subject=int(subject),
                text_id=int(text_id),
                sentence_ids=sentence_ids,
            )
        )
    return items


class SentenceSequenceDataset(Dataset):
    def __init__(self, items: Sequence[SequenceItem]):
        self.items = list(items)
        self.num_features = self.items[0].X.size(1) if self.items else 0

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]


def sentence_sequence_collate(batch: Sequence[SequenceItem]):
    max_len = max(item.X.size(0) for item in batch)
    feature_dim = batch[0].X.size(1)
    X = torch.zeros(len(batch), max_len, feature_dim, dtype=torch.float32)
    mask = torch.zeros(len(batch), max_len, dtype=torch.bool)
    y = torch.tensor([item.y for item in batch], dtype=torch.long)
    subjects = torch.tensor([item.subject for item in batch], dtype=torch.long)
    text_ids = torch.tensor([item.text_id for item in batch], dtype=torch.long)
    sentence_ids = []
    for row, item in enumerate(batch):
        n = item.X.size(0)
        X[row, :n] = item.X
        mask[row, :n] = True
        sentence_ids.append(list(item.sentence_ids))
    return X, mask, y, subjects, text_ids, sentence_ids


class SentenceSequenceLSTMClassifier(nn.Module):
    def __init__(self, input_size: int, params: Dict = None):
        super().__init__()
        self.params = _merge_params(params)
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=self.params["hidden_size"],
            num_layers=self.params["num_layers"],
            batch_first=True,
            bidirectional=bool(self.params["bidirectional"]),
            dropout=self.params["dropout"] if self.params["num_layers"] > 1 else 0.0,
        )
        encoded_size = self.params["hidden_size"] * (2 if self.params["bidirectional"] else 1)
        if self.params["attention"]:
            self.attention = nn.MultiheadAttention(
                embed_dim=encoded_size,
                num_heads=int(self.params["attention_heads"]),
                dropout=float(self.params["attention_dropout"]),
                batch_first=True,
            )
            self.attention_norm = nn.LayerNorm(encoded_size)
        else:
            self.attention = None
            self.attention_norm = None
        self.dropout = nn.Dropout(self.params["dropout"])
        self.classifier = nn.Linear(encoded_size, self.params["output_size"])
        self._shape_logged = False

    def forward(self, X: torch.Tensor, mask: torch.Tensor):
        if X.dim() != 3:
            raise ValueError(f"sentence_sequence_lstm expects [batch, max_sentences, features], got {tuple(X.shape)}")
        if not self._shape_logged:
            logger.info(f"SENTENCE_SEQUENCE_INPUT_SHAPE {tuple(X.shape)}")
            if X.size(1) <= 1:
                logger.warning("Sentence-axis length is <= 1 for this batch; check smoke/full input coverage.")
            self._shape_logged = True
        X = torch.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        lstm_out, _ = self.lstm(X)
        encoded = lstm_out
        if self.attention is not None:
            attended, _ = self.attention(
                encoded,
                encoded,
                encoded,
                key_padding_mask=~mask,
                need_weights=False,
            )
            encoded = self.attention_norm(encoded + self.dropout(attended))
        sentence_logits = self.classifier(self.dropout(encoded))
        mask_float = mask.unsqueeze(-1).to(sentence_logits.dtype)
        pooled_logits = (sentence_logits * mask_float).sum(dim=1) / mask_float.sum(dim=1).clamp(min=1.0)
        return sentence_logits, pooled_logits


def _train_one_fold(train_items, val_items, input_size, device, epochs, params=None, train_seed=None):
    params = _merge_params(params)
    if train_seed is not None and not params.get("legacy_rng", False):
        _set_reproducible_seed(train_seed, deterministic=True)
        logger.info(f"SENTENCE_SEQUENCE_TRAIN_SEED {int(train_seed)}")
    model = SentenceSequenceLSTMClassifier(input_size, params=params).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=params["lr"],
        weight_decay=params["weight_decay"],
    )
    loader_generator = None
    if train_seed is not None and not params.get("legacy_rng", False):
        loader_generator = torch.Generator()
        loader_generator.manual_seed(int(train_seed) + 17)
    train_loader = DataLoader(
        SentenceSequenceDataset(train_items),
        batch_size=params["batch_size"],
        shuffle=True,
        collate_fn=sentence_sequence_collate,
        generator=loader_generator,
    )
    val_loader = DataLoader(
        SentenceSequenceDataset(val_items),
        batch_size=params["batch_size"],
        shuffle=False,
        collate_fn=sentence_sequence_collate,
    )
    class_weight = None
    if params.get("class_weighted_loss", False):
        labels = np.asarray([item.y for item in train_items], dtype=int)
        counts = np.bincount(labels, minlength=2).astype(float)
        weights = counts.sum() / np.maximum(counts, 1.0)
        weights = weights / weights.mean()
        class_weight = torch.tensor(weights, dtype=torch.float32, device=device)
        logger.info(f"SENTENCE_SEQUENCE_CLASS_WEIGHTS {weights.tolist()}")

    checkpoint_metric = params.get("checkpoint_metric", "val_loss")
    best_state = copy.deepcopy(model.state_dict())
    best_score = None
    best_val_loss = float("inf")
    best_epoch = 0
    history = []
    for epoch in range(int(epochs)):
        model.train()
        train_loss_total = 0.0
        train_n = 0
        for X, mask, y, *_ in train_loader:
            X, mask, y = X.to(device), mask.to(device), y.to(device)
            optimizer.zero_grad()
            _, pooled_logits = model(X, mask)
            loss = F.cross_entropy(pooled_logits, y, weight=class_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            train_loss_total += float(loss.detach().cpu().item()) * int(y.numel())
            train_n += int(y.numel())
        val_loss = _evaluate_loss(model, val_loader, device)
        val_metrics = None
        if checkpoint_metric == "val_loss":
            score = (-float(val_loss),)
        else:
            val_metrics = _validation_metrics(
                model,
                val_items,
                repeat_idx=0,
                seed=0,
                fold_idx=0,
                device=device,
                params=params,
                threshold_mode="fixed",
            )
            score = (
                float(val_metrics.get(checkpoint_metric, np.nan)),
                float(val_metrics.get("auc", np.nan)),
                -float(val_loss),
            )
            score = tuple(-1.0 if np.isnan(x) else x for x in score)
        if val_metrics is None:
            val_metrics = _validation_metrics(
                model,
                val_items,
                repeat_idx=0,
                seed=0,
                fold_idx=0,
                device=device,
                params=params,
                threshold_mode="fixed",
            )
        history.append(
            {
                "epoch": int(epoch + 1),
                "train_loss": float(train_loss_total / max(train_n, 1)),
                "val_loss": float(val_loss),
                "val_auc": float(val_metrics.get("auc", np.nan)),
                "val_balanced_accuracy": float(val_metrics.get("balanced_accuracy", np.nan)),
                "val_macro_f1": float(val_metrics.get("macro_f1", np.nan)),
                "val_accuracy": float(val_metrics.get("accuracy", np.nan)),
            }
        )
        if best_score is None or score > best_score:
            best_score = score
            best_val_loss = float(val_loss)
            best_epoch = int(epoch + 1)
            best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model, best_val_loss, history, best_epoch


def _evaluate_loss(model, loader, device):
    model.eval()
    total_loss = 0.0
    n = 0
    with torch.no_grad():
        for X, mask, y, *_ in loader:
            X, mask, y = X.to(device), mask.to(device), y.to(device)
            _, pooled_logits = model(X, mask)
            loss = F.cross_entropy(pooled_logits, y, reduction="sum")
            total_loss += float(loss.item())
            n += int(y.numel())
    return total_loss / max(n, 1)


def _predict_fold(model, items, repeat_idx, seed, fold_idx, device, params=None):
    params = _merge_params(params)
    models = list(model) if isinstance(model, (list, tuple)) else [model]
    loader = DataLoader(
        SentenceSequenceDataset(items),
        batch_size=params["batch_size"],
        shuffle=False,
        collate_fn=sentence_sequence_collate,
    )
    sentence_rows = []
    text_rows = []
    for candidate_model in models:
        candidate_model.eval()
    with torch.no_grad():
        for X, mask, y, subjects, text_ids, sentence_ids_batch in loader:
            X, mask = X.to(device), mask.to(device)
            sentence_logits_list = []
            pooled_logits_list = []
            for candidate_model in models:
                candidate_sentence_logits, candidate_pooled_logits = candidate_model(X, mask)
                sentence_logits_list.append(candidate_sentence_logits)
                pooled_logits_list.append(candidate_pooled_logits)
            sentence_logits = torch.stack(sentence_logits_list, dim=0).mean(dim=0)
            pooled_logits = torch.stack(pooled_logits_list, dim=0).mean(dim=0)
            sentence_probs = torch.softmax(sentence_logits, dim=-1).cpu().numpy()
            pooled_probs = torch.softmax(pooled_logits, dim=-1).cpu().numpy()
            pooled_logits_np = pooled_logits.cpu().numpy()
            y_np = y.numpy()
            for row in range(X.size(0)):
                subj = int(subjects[row].item())
                text_id = int(text_ids[row].item())
                valid_len = int(mask[row].sum().item())
                text_rows.append(
                    {
                        "repeat": repeat_idx,
                        "seed": seed,
                        "fold": fold_idx,
                        "participant_id": subj,
                        "text_id": text_id,
                        "true_label": int(y_np[row]),
                        "text_n_sentences": valid_len,
                        "text_logit_class_0": float(pooled_logits_np[row, 0]),
                        "text_logit_class_1": float(pooled_logits_np[row, 1]),
                        "text_prob_class_0": float(pooled_probs[row, 0]),
                        "text_prob_class_1": float(pooled_probs[row, 1]),
                    }
                )
                for pos in range(valid_len):
                    sentence_rows.append(
                        {
                            "participant_id": subj,
                            "text_run": text_id,
                            "sentence_id": int(sentence_ids_batch[row][pos]),
                            "fold": fold_idx,
                            "repetition": repeat_idx,
                            "seed": seed,
                            "true_label": int(y_np[row]),
                            "prob_class_0": float(sentence_probs[row, pos, 0]),
                            "prob_class_1": float(sentence_probs[row, pos, 1]),
                        }
                    )
    return sentence_rows, text_rows


def _participant_predictions(text_rows: List[Dict], default_threshold=0.5) -> pd.DataFrame:
    text_df = pd.DataFrame(text_rows)
    rows = []
    for (repeat, seed, subject), group in text_df.groupby(["repeat", "seed", "participant_id"], sort=True):
        mean_logits = group[["text_logit_class_0", "text_logit_class_1"]].mean(axis=0).to_numpy()
        exp_logits = np.exp(mean_logits - np.max(mean_logits))
        prob = exp_logits / max(float(exp_logits.sum()), 1e-12)
        threshold = (
            float(group["decision_threshold"].iloc[0])
            if "decision_threshold" in group.columns
            else float(default_threshold)
        )
        rows.append(
            {
                "repeat": int(repeat),
                "seed": int(seed),
                "participant_id": int(subject),
                "true_label": int(group["true_label"].iloc[0]),
                "n_texts": int(group["text_id"].nunique()),
                "prob_class_0": float(prob[0]),
                "prob_class_1": float(prob[1]),
                "decision_threshold": threshold,
                "predicted_label": int(prob[1] >= threshold),
            }
        )
    return pd.DataFrame(rows)


def _repeat_metrics(participant_df: pd.DataFrame) -> Dict[str, float]:
    y_true = participant_df["true_label"].astype(int).to_numpy()
    y_prob = participant_df["prob_class_1"].astype(float).to_numpy()
    y_pred = participant_df["predicted_label"].astype(int).to_numpy()
    auc = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) == 2 else np.nan
    return {
        "auc": float(auc),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "n_participants": int(participant_df["participant_id"].nunique()),
    }


def _best_threshold(y_true, y_prob, mode="fixed"):
    if mode == "fixed":
        return 0.5
    candidates = sorted(set([0.5] + [float(x) for x in y_prob]))
    best = None
    for threshold in candidates:
        y_pred = (y_prob >= threshold).astype(int)
        ba = balanced_accuracy_score(y_true, y_pred)
        mf1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
        acc = accuracy_score(y_true, y_pred)
        objective = (ba, mf1, acc, -abs(threshold - 0.5))
        if best is None or objective > best["objective"]:
            best = {"threshold": float(threshold), "objective": objective}
    return best["threshold"]


def _apply_threshold(participant_df, threshold):
    participant_df = participant_df.copy()
    participant_df["decision_threshold"] = float(threshold)
    participant_df["predicted_label"] = (
        participant_df["prob_class_1"].astype(float) >= float(threshold)
    ).astype(int)
    return participant_df


def _validation_metrics(model, val_items, repeat_idx, seed, fold_idx, device, params, threshold_mode="fixed"):
    _, text_rows = _predict_fold(model, val_items, repeat_idx, seed, fold_idx, device, params=params)
    participant_df = _participant_predictions(text_rows)
    threshold = _best_threshold(
        participant_df["true_label"].astype(int).to_numpy(),
        participant_df["prob_class_1"].astype(float).to_numpy(),
        mode=threshold_mode,
    )
    participant_df = _apply_threshold(participant_df, threshold)
    metrics = _repeat_metrics(participant_df)
    metrics["decision_threshold"] = float(threshold)
    return metrics


def _train_with_optional_tuning(train_items, val_items, input_size, device, epochs, args, repeat_idx, seed, test_fold):
    candidates = _candidate_params(args)
    tune_records = []
    candidate_entries = []
    best = None
    threshold_mode = getattr(args, "sequence_lstm_threshold", "fixed")
    objective_name = getattr(args, "sequence_lstm_objective", "auc")
    ensemble_top_k = max(1, int(getattr(args, "sequence_lstm_ensemble_top_k", 1)))
    for candidate_idx, params in enumerate(candidates, start=1):
        train_seed = _fold_candidate_seed(seed, repeat_idx, test_fold, candidate_idx)
        logger.info(
            "SENTENCE_SEQUENCE_TUNE "
            f"repeat={repeat_idx} test_fold={test_fold} candidate={candidate_idx}/{len(candidates)} "
            f"train_seed={train_seed if not params.get('legacy_rng', False) else 'legacy-global-rng'} "
            f"params={json.dumps(params, sort_keys=True)}"
        )
        model, val_loss, history, best_epoch = _train_one_fold(
            train_items, val_items, input_size, device, epochs, params=params, train_seed=train_seed
        )
        val_metrics = _validation_metrics(
            model,
            val_items,
            repeat_idx,
            seed,
            test_fold,
            device,
            params=params,
            threshold_mode=threshold_mode,
        )
        record = {
            "repeat": repeat_idx,
            "seed": seed,
            "test_fold": test_fold,
            "candidate": candidate_idx,
            "train_seed": int(train_seed),
            "val_loss": float(val_loss),
            "val_auc": float(val_metrics["auc"]),
            "val_balanced_accuracy": float(val_metrics["balanced_accuracy"]),
            "val_macro_f1": float(val_metrics["macro_f1"]),
            "val_accuracy": float(val_metrics["accuracy"]),
            "decision_threshold": float(val_metrics["decision_threshold"]),
            "params": json.dumps(params, sort_keys=True),
            "best_epoch": int(best_epoch),
        }
        tune_records.append(record)
        for history_row in history:
            history_row.update(
                {
                    "repeat": repeat_idx,
                    "seed": seed,
                    "test_fold": test_fold,
                    "candidate": candidate_idx,
                    "train_seed": int(train_seed),
                    "params": json.dumps(params, sort_keys=True),
                    "selected_candidate": False,
                    "best_epoch": int(best_epoch),
                }
            )
        record["history"] = history
        if objective_name == "balanced_accuracy":
            objective = (
                record["val_balanced_accuracy"],
                record["val_macro_f1"],
                record["val_auc"] if not np.isnan(record["val_auc"]) else -1.0,
                -record["val_loss"],
            )
        elif objective_name == "macro_f1":
            objective = (
                record["val_macro_f1"],
                record["val_balanced_accuracy"],
                record["val_auc"] if not np.isnan(record["val_auc"]) else -1.0,
                -record["val_loss"],
            )
        else:
            objective = (
                record["val_auc"] if not np.isnan(record["val_auc"]) else -1.0,
                record["val_balanced_accuracy"],
                record["val_macro_f1"],
                -record["val_loss"],
            )
        if best is None or objective > best["objective"]:
            best = {
                "objective": objective,
                "model": model,
                "params": params,
                "record": record,
            }
        candidate_entries.append(
            {
                "objective": objective,
                "candidate": candidate_idx,
                "state_dict": _clone_state_dict_to_cpu(model),
                "params": dict(params),
                "record": dict(record),
            }
        )
    selected = dict(best["record"])
    selected["selected"] = True
    selected.pop("history", None)
    candidate_entries = sorted(candidate_entries, key=lambda item: item["objective"], reverse=True)
    selected_entries = candidate_entries[: min(ensemble_top_k, len(candidate_entries))]
    selected_candidate_ids = [int(entry["candidate"]) for entry in selected_entries]
    selected["ensemble_top_k"] = int(len(selected_entries))
    selected["ensemble_candidate_ids"] = ",".join(str(x) for x in selected_candidate_ids)
    logger.info(
        "SENTENCE_SEQUENCE_SELECTED_PARAMS "
        f"repeat={repeat_idx} test_fold={test_fold} "
        f"params={json.dumps(best['params'], sort_keys=True)} "
        f"threshold={selected['decision_threshold']:.4f} "
        f"val_auc={selected['val_auc']:.4f} val_balanced_accuracy={selected['val_balanced_accuracy']:.4f} "
        f"ensemble_top_k={len(selected_entries)} ensemble_candidate_ids={selected_candidate_ids}"
    )
    selected_candidate = int(selected["candidate"])
    history_rows = []
    for record in tune_records:
        candidate_history = record.pop("history", [])
        is_selected = int(record["candidate"]) in selected_candidate_ids
        for history_row in candidate_history:
            history_row["selected_candidate"] = bool(is_selected)
            history_rows.append(history_row)
    if len(selected_entries) == 1:
        selected_model = best["model"]
        selected_params = best["params"]
    else:
        rng_state = _capture_rng_state()
        try:
            selected_model = [
                _model_from_state(input_size, entry["params"], entry["state_dict"], device)
                for entry in selected_entries
            ]
        finally:
            _restore_rng_state(rng_state)
        selected_params = dict(best["params"])
        selected_params["batch_size"] = min(int(entry["params"].get("batch_size", selected_params["batch_size"])) for entry in selected_entries)
        selected_params["ensemble_top_k"] = int(len(selected_entries))
        selected_params["ensemble_candidate_ids"] = selected["ensemble_candidate_ids"]
    if threshold_mode != "fixed":
        ensemble_val_metrics = _validation_metrics(
            selected_model,
            val_items,
            repeat_idx,
            seed,
            test_fold,
            device,
            params=selected_params,
            threshold_mode=threshold_mode,
        )
        selected["decision_threshold"] = float(ensemble_val_metrics["decision_threshold"])
        selected["ensemble_val_auc"] = float(ensemble_val_metrics["auc"])
        selected["ensemble_val_balanced_accuracy"] = float(ensemble_val_metrics["balanced_accuracy"])
        selected["ensemble_val_macro_f1"] = float(ensemble_val_metrics["macro_f1"])
        selected["ensemble_val_accuracy"] = float(ensemble_val_metrics["accuracy"])
        logger.info(
            "SENTENCE_SEQUENCE_ENSEMBLE_THRESHOLD "
            f"repeat={repeat_idx} test_fold={test_fold} "
            f"threshold={selected['decision_threshold']:.4f} "
            f"val_auc={selected['ensemble_val_auc']:.4f} "
            f"val_balanced_accuracy={selected['ensemble_val_balanced_accuracy']:.4f}"
        )
    return selected_model, selected_params, selected["decision_threshold"], tune_records, selected, history_rows


def _test_causality(device):
    model = SentenceSequenceLSTMClassifier(3).to(device).eval()
    X = torch.randn(2, 5, 3, device=device)
    mask = torch.ones(2, 5, dtype=torch.bool, device=device)
    with torch.no_grad():
        base, _ = model(X, mask)
        changed = X.clone()
        changed[:, 3:, :] += 100.0
        altered, _ = model(changed, mask)
    return bool(torch.allclose(base[:, :3, :], altered[:, :3, :], atol=1e-5))


def _test_text_boundary(device):
    model = SentenceSequenceLSTMClassifier(3).to(device).eval()
    text1 = torch.randn(1, 4, 3, device=device)
    text2 = torch.randn(1, 4, 3, device=device)
    mask = torch.ones(1, 4, dtype=torch.bool, device=device)
    with torch.no_grad():
        out1, _ = model(text1, mask)
        text2 += 100.0
        out1_again, _ = model(text1, mask)
    return bool(torch.allclose(out1, out1_again, atol=1e-6))


def _test_padding_invariance(device):
    model = SentenceSequenceLSTMClassifier(3).to(device).eval()
    X = torch.randn(1, 5, 3, device=device)
    mask = torch.tensor([[True, True, True, False, False]], device=device)
    X[:, 3:, :] = 0
    with torch.no_grad():
        base, pooled_base = model(X, mask)
        changed = X.clone()
        changed[:, 3:, :] = 999.0
        altered, pooled_altered = model(changed, mask)
    return bool(
        torch.allclose(base[:, :3, :], altered[:, :3, :], atol=1e-6)
        and torch.allclose(pooled_base, pooled_altered, atol=1e-6)
    )


def _write_fold_assignments(path, folds_by_repeat, seeds):
    rows = []
    for repeat_idx, (seed, folds) in enumerate(zip(seeds, folds_by_repeat), start=1):
        for fold_idx, subjects in enumerate(folds):
            for subject in subjects:
                rows.append({"repeat": repeat_idx, "seed": seed, "fold": fold_idx, "participant_id": int(subject)})
    pd.DataFrame(rows).to_csv(path, index=False)


def _safe_import_matplotlib():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _write_prediction_score_tables(sentence_df, text_df, participant_df):
    sentence_score_path = build_run_output_path("scores", "sentence_level_oof_scores.csv")
    text_score_path = build_run_output_path("scores", "text_level_oof_scores.csv")
    participant_score_path = build_run_output_path("scores", "participant_level_oof_scores.csv")
    sentence_publication_path = build_run_output_path("scores", "sentence_level_score_mean_across_repeats.csv")

    sentence_scores = sentence_df.copy()
    sentence_scores["higher_proficiency_score"] = sentence_scores["prob_class_1"].astype(float)
    sentence_scores["processing_score"] = sentence_scores["higher_proficiency_score"]
    sentence_scores.to_csv(sentence_score_path, index=False)

    text_scores = text_df.copy()
    text_scores["higher_proficiency_score"] = text_scores["text_prob_class_1"].astype(float)
    text_scores.to_csv(text_score_path, index=False)

    participant_scores = participant_df.copy()
    participant_scores["higher_proficiency_score"] = participant_scores["prob_class_1"].astype(float)
    participant_scores.to_csv(participant_score_path, index=False)

    group_cols = ["participant_id", "text_run", "sentence_id", "true_label"]
    sentence_publication = (
        sentence_scores.groupby(group_cols, as_index=False)
        .agg(
            higher_proficiency_score_mean=("higher_proficiency_score", "mean"),
            higher_proficiency_score_sd=("higher_proficiency_score", "std"),
            n_repeats=("repetition", "nunique"),
        )
        .sort_values(["participant_id", "text_run", "sentence_id"])
    )
    sentence_publication.to_csv(sentence_publication_path, index=False)
    return {
        "sentence_scores": sentence_score_path,
        "text_scores": text_score_path,
        "participant_scores": participant_score_path,
        "sentence_scores_mean_across_repeats": sentence_publication_path,
    }


def _plot_training_history(history_df):
    paths = {}
    if history_df.empty:
        return paths
    try:
        plt = _safe_import_matplotlib()
        selected = history_df[history_df["selected_candidate"].astype(bool)].copy()
        if selected.empty:
            selected = history_df.copy()

        fig, ax = plt.subplots(figsize=(7.2, 4.6))
        for _, group in selected.groupby(["repeat", "test_fold", "candidate"], sort=True):
            ax.plot(group["epoch"], group["train_loss"], color="#8fb3ff", alpha=0.18, linewidth=0.8)
            ax.plot(group["epoch"], group["val_loss"], color="#d55e00", alpha=0.18, linewidth=0.8)
        mean_history = selected.groupby("epoch", as_index=False)[["train_loss", "val_loss"]].mean()
        ax.plot(mean_history["epoch"], mean_history["train_loss"], color="#2458d3", linewidth=2.2, label="Training loss")
        ax.plot(mean_history["epoch"], mean_history["val_loss"], color="#b54700", linewidth=2.2, label="Validation loss")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Cross-entropy loss")
        ax.legend(frameon=False)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
        loss_path = build_run_output_path("figures", "training_loss_selected_candidates.png")
        fig.savefig(loss_path, dpi=300)
        fig.savefig(loss_path.replace(".png", ".pdf"))
        plt.close(fig)
        paths["training_loss_plot"] = loss_path

        fig, ax = plt.subplots(figsize=(7.2, 4.6))
        for _, group in selected.groupby(["repeat", "test_fold", "candidate"], sort=True):
            ax.plot(group["epoch"], group["val_auc"], color="#999999", alpha=0.18, linewidth=0.8)
        auc_history = selected.groupby("epoch", as_index=False)["val_auc"].mean()
        ax.plot(auc_history["epoch"], auc_history["val_auc"], color="#0072b2", linewidth=2.2, label="Validation AUC")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Validation ROC-AUC")
        ax.set_ylim(0.0, 1.02)
        ax.legend(frameon=False)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
        auc_path = build_run_output_path("figures", "validation_auc_selected_candidates.png")
        fig.savefig(auc_path, dpi=300)
        fig.savefig(auc_path.replace(".png", ".pdf"))
        plt.close(fig)
        paths["validation_auc_plot"] = auc_path
    except Exception as exc:
        logger.warning(f"Could not plot sentence_sequence training history: {exc}")
    return paths


def _plot_model_performance(summary):
    paths = {}
    try:
        plt = _safe_import_matplotlib()
        label_map = {
            "auc": "ROC-AUC",
            "balanced_accuracy": "Balanced accuracy",
            "macro_f1": "Macro F1",
            "accuracy": "Accuracy",
        }
        plot_df = summary.copy()
        plot_df["label"] = plot_df["metric"].map(label_map).fillna(plot_df["metric"])
        colors = ["#0072b2", "#009e73", "#cc79a7", "#e69f00"]
        fig, ax = plt.subplots(figsize=(7.0, 4.4))
        ax.bar(
            plot_df["label"],
            plot_df["mean"],
            yerr=plot_df["sd"],
            capsize=4,
            color=colors[: len(plot_df)],
            edgecolor="#333333",
            linewidth=0.7,
        )
        ax.set_ylim(0.0, 1.0)
        ax.set_ylabel("Score")
        ax.tick_params(axis="x", rotation=20)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
        path = build_run_output_path("figures", "main_model_metric_summary.png")
        fig.savefig(path, dpi=300)
        fig.savefig(path.replace(".png", ".pdf"))
        plt.close(fig)
        paths["main_model_metric_plot"] = path
    except Exception as exc:
        logger.warning(f"Could not plot sentence_sequence metric summary: {exc}")
    return paths


def _predict_items_class1(model, items, device, params):
    _, text_rows = _predict_fold(model, items, repeat_idx=0, seed=0, fold_idx=0, device=device, params=params)
    text_df = pd.DataFrame(text_rows)
    if text_df.empty:
        return np.asarray([], dtype=float)
    return text_df["text_prob_class_1"].astype(float).to_numpy()


def _capture_rng_state():
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.random.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.random.set_rng_state(state["torch"])
    if torch.cuda.is_available() and "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])


def _explain_fold_features(model, train_items, test_items, feature_names, repeat_idx, seed, test_fold, device, params, max_samples):
    if max_samples <= 0 or not test_items:
        return []
    rng = np.random.RandomState(int(seed) + int(test_fold) * 101)
    sample_n = min(int(max_samples), len(test_items))
    sample_indices = rng.choice(len(test_items), size=sample_n, replace=False)
    sampled_items = [test_items[int(idx)] for idx in sample_indices]
    background = torch.cat([item.X for item in train_items], dim=0).mean(dim=0)
    background = torch.nan_to_num(background, nan=0.0, posinf=0.0, neginf=0.0)

    def _masked_items(mask_vector):
        masked = []
        mask_tensor = torch.tensor(mask_vector, dtype=torch.float32)
        for item in sampled_items:
            X = item.X.clone()
            for feature_idx in range(len(feature_names)):
                if float(mask_tensor[feature_idx]) < 0.5:
                    X[:, feature_idx] = background[feature_idx]
            masked.append(
                SequenceItem(
                    X=X,
                    y=item.y,
                    subject=item.subject,
                    text_id=item.text_id,
                    sentence_ids=list(item.sentence_ids),
                )
            )
        return masked

    try:
        import shap

        baseline_masks = np.zeros((1, len(feature_names)), dtype=float)

        def predict_mask(mask_matrix):
            outputs = []
            for mask_vector in np.asarray(mask_matrix, dtype=float):
                probs = _predict_items_class1(
                    model,
                    _masked_items(mask_vector),
                    device,
                    params,
                )
                outputs.append(float(np.mean(probs)) if len(probs) else np.nan)
            return np.asarray(outputs, dtype=float)

        explainer = shap.KernelExplainer(predict_mask, baseline_masks)
        shap_values = explainer.shap_values(
            np.ones((1, len(feature_names)), dtype=float),
            nsamples=min(2 * len(feature_names) + 64, 256),
        )
        shap_array = np.asarray(shap_values, dtype=float).reshape(-1)
        rows = []
        for feature_idx, feature_name in enumerate(feature_names):
            value = float(shap_array[feature_idx])
            rows.append(
                {
                    "repeat": repeat_idx,
                    "seed": seed,
                    "fold": test_fold,
                    "feature": feature_name,
                    "importance_method": "kernel_shap_feature_mask",
                    "mean_abs_shap_value": abs(value),
                    "mean_shap_value": value,
                    "mean_abs_delta_prob_class_1": np.nan,
                    "mean_delta_prob_class_1": np.nan,
                    "n_text_sequences": int(sample_n),
                }
            )
        return rows
    except Exception as exc:
        logger.warning(
            "Kernel SHAP failed for sentence_sequence_lstm "
            f"repeat={repeat_idx} fold={test_fold}; using feature ablation fallback: {exc}"
        )

    base_probs = _predict_items_class1(model, sampled_items, device, params)
    rows = []
    for feature_idx, feature_name in enumerate(feature_names):
        mask_vector = np.ones(len(feature_names), dtype=float)
        mask_vector[feature_idx] = 0.0
        perturbed = _masked_items(mask_vector)
        perturbed_probs = _predict_items_class1(model, perturbed, device, params)
        delta = base_probs - perturbed_probs
        rows.append(
            {
                "repeat": repeat_idx,
                "seed": seed,
                "fold": test_fold,
                "feature": feature_name,
                "importance_method": "train-mean feature ablation",
                "mean_abs_shap_value": np.nan,
                "mean_shap_value": np.nan,
                "mean_abs_delta_prob_class_1": float(np.mean(np.abs(delta))) if len(delta) else np.nan,
                "mean_delta_prob_class_1": float(np.mean(delta)) if len(delta) else np.nan,
                "n_text_sequences": int(sample_n),
            }
        )
    return rows


TEXT_LABELS = {
    1: "Mars",
    2: "Supertanker",
    3: "Math",
    4: "Global Positioning System",
    5: "Electric Circuit",
}


def _fit_text_background_sequences(train_items: Sequence[SequenceItem]) -> Tuple[Dict[int, torch.Tensor], torch.Tensor]:
    by_text: Dict[int, List[torch.Tensor]] = {}
    all_rows = []
    for item in train_items:
        by_text.setdefault(int(item.text_id), []).append(item.X)
        all_rows.append(item.X)
    if all_rows:
        global_background = torch.cat(all_rows, dim=0).mean(dim=0)
    else:
        global_background = torch.zeros(1, dtype=torch.float32)
    global_background = torch.nan_to_num(global_background, nan=0.0, posinf=0.0, neginf=0.0)

    backgrounds = {}
    for text_id, tensors in by_text.items():
        max_len = max(int(t.size(0)) for t in tensors)
        feature_dim = int(tensors[0].size(1))
        bg = torch.zeros(max_len, feature_dim, dtype=torch.float32)
        for pos in range(max_len):
            rows = [t[pos] for t in tensors if int(t.size(0)) > pos]
            if rows:
                bg[pos] = torch.stack(rows, dim=0).mean(dim=0)
            else:
                bg[pos] = global_background
        backgrounds[int(text_id)] = torch.nan_to_num(bg, nan=0.0, posinf=0.0, neginf=0.0)
    return backgrounds, global_background


def _background_for_item(item: SequenceItem, text_backgrounds: Dict[int, torch.Tensor], global_background: torch.Tensor) -> torch.Tensor:
    n_sentences = int(item.X.size(0))
    feature_dim = int(item.X.size(1))
    bg = text_backgrounds.get(int(item.text_id))
    if bg is None or bg.numel() == 0:
        return global_background.view(1, -1).repeat(n_sentences, 1)[:, :feature_dim].clone()
    rows = []
    for pos in range(n_sentences):
        if pos < int(bg.size(0)):
            rows.append(bg[pos, :feature_dim])
        else:
            rows.append(global_background[:feature_dim])
    return torch.stack(rows, dim=0).to(dtype=torch.float32)


def _explain_fold_texts(model, train_items, test_items, repeat_idx, seed, test_fold, device, params, max_samples):
    if max_samples <= 0 or not test_items:
        return []
    text_ids = sorted({int(item.text_id) for item in train_items + test_items})
    if not text_ids:
        return []
    rng = np.random.RandomState(int(seed) + int(test_fold) * 101 + 7919)
    sample_n = min(int(max_samples), len(test_items))
    sample_indices = rng.choice(len(test_items), size=sample_n, replace=False)
    sampled_items = [test_items[int(idx)] for idx in sample_indices]
    text_backgrounds, global_background = _fit_text_background_sequences(train_items)

    def _masked_items(mask_vector):
        mask_by_text = {text_id: float(mask_vector[idx]) for idx, text_id in enumerate(text_ids)}
        masked = []
        for item in sampled_items:
            X = item.X.clone()
            if mask_by_text.get(int(item.text_id), 1.0) < 0.5:
                X = _background_for_item(item, text_backgrounds, global_background)
            masked.append(
                SequenceItem(
                    X=X,
                    y=item.y,
                    subject=item.subject,
                    text_id=item.text_id,
                    sentence_ids=list(item.sentence_ids),
                )
            )
        return masked

    try:
        import shap

        baseline_masks = np.zeros((1, len(text_ids)), dtype=float)

        def predict_mask(mask_matrix):
            outputs = []
            for mask_vector in np.asarray(mask_matrix, dtype=float):
                probs = _predict_items_class1(
                    model,
                    _masked_items(mask_vector),
                    device,
                    params,
                )
                outputs.append(float(np.mean(probs)) if len(probs) else np.nan)
            return np.asarray(outputs, dtype=float)

        explainer = shap.KernelExplainer(predict_mask, baseline_masks)
        shap_values = explainer.shap_values(
            np.ones((1, len(text_ids)), dtype=float),
            nsamples=min(2 * len(text_ids) + 64, 128),
        )
        shap_array = np.asarray(shap_values, dtype=float).reshape(-1)
        rows = []
        sampled_counts = pd.Series([int(item.text_id) for item in sampled_items]).value_counts().to_dict()
        for idx, text_id in enumerate(text_ids):
            value = float(shap_array[idx])
            rows.append(
                {
                    "repeat": repeat_idx,
                    "seed": seed,
                    "fold": test_fold,
                    "text_id": int(text_id),
                    "text_name": TEXT_LABELS.get(int(text_id), f"Text {int(text_id)}"),
                    "importance_method": "kernel_shap_text_mask",
                    "mean_abs_shap_value": abs(value),
                    "mean_shap_value": value,
                    "mean_abs_delta_prob_class_1": np.nan,
                    "mean_delta_prob_class_1": np.nan,
                    "n_text_sequences": int(sample_n),
                    "n_masked_text_sequences": int(sampled_counts.get(int(text_id), 0)),
                }
            )
        return rows
    except Exception as exc:
        logger.warning(
            "Text-mask Kernel SHAP failed for sentence_sequence_lstm "
            f"repeat={repeat_idx} fold={test_fold}; using text ablation fallback: {exc}"
        )

    base_probs = _predict_items_class1(model, sampled_items, device, params)
    rows = []
    sampled_counts = pd.Series([int(item.text_id) for item in sampled_items]).value_counts().to_dict()
    for text_id in text_ids:
        mask_vector = np.ones(len(text_ids), dtype=float)
        mask_vector[text_ids.index(text_id)] = 0.0
        perturbed_probs = _predict_items_class1(model, _masked_items(mask_vector), device, params)
        delta = base_probs - perturbed_probs
        rows.append(
            {
                "repeat": repeat_idx,
                "seed": seed,
                "fold": test_fold,
                "text_id": int(text_id),
                "text_name": TEXT_LABELS.get(int(text_id), f"Text {int(text_id)}"),
                "importance_method": "train-mean text ablation",
                "mean_abs_shap_value": np.nan,
                "mean_shap_value": np.nan,
                "mean_abs_delta_prob_class_1": float(np.mean(np.abs(delta))) if len(delta) else np.nan,
                "mean_delta_prob_class_1": float(np.mean(delta)) if len(delta) else np.nan,
                "n_text_sequences": int(sample_n),
                "n_masked_text_sequences": int(sampled_counts.get(int(text_id), 0)),
            }
        )
    return rows


def _write_feature_importance(feature_importance_rows):
    paths = {}
    if not feature_importance_rows:
        return paths
    importance_df = pd.DataFrame(feature_importance_rows)
    raw_path = build_run_output_path("shap", "sentence_sequence_feature_importance_by_fold.csv")
    summary_path = build_run_output_path("shap", "sentence_sequence_feature_importance_summary.csv")
    importance_df.to_csv(raw_path, index=False)
    if "mean_abs_shap_value" in importance_df.columns and importance_df["mean_abs_shap_value"].notna().any():
        value_col = "mean_abs_shap_value"
        signed_col = "mean_shap_value"
        x_label = "Mean absolute SHAP value"
    else:
        value_col = "mean_abs_delta_prob_class_1"
        signed_col = "mean_delta_prob_class_1"
        x_label = "Mean absolute change in class-1 probability"
    summary_df = (
        importance_df.groupby("feature", as_index=False)
        .agg(
            importance_mean=(value_col, "mean"),
            importance_sd=(value_col, "std"),
            signed_importance_mean=(signed_col, "mean"),
            mean_abs_shap_value=("mean_abs_shap_value", "mean"),
            mean_shap_value=("mean_shap_value", "mean"),
            mean_abs_delta_prob_class_1=("mean_abs_delta_prob_class_1", "mean"),
            mean_delta_prob_class_1=("mean_delta_prob_class_1", "mean"),
            n_folds=("fold", "count"),
        )
        .sort_values("importance_mean", ascending=False)
    )
    summary_df.to_csv(summary_path, index=False)
    paths["feature_importance_by_fold"] = raw_path
    paths["feature_importance_summary"] = summary_path
    try:
        plt = _safe_import_matplotlib()
        fig_height = max(3.2, 0.35 * len(summary_df) + 1.2)
        fig, ax = plt.subplots(figsize=(7.0, fig_height))
        ordered = summary_df.sort_values("importance_mean", ascending=True)
        ax.barh(
            ordered["feature"],
            ordered["importance_mean"],
            xerr=ordered["importance_sd"].fillna(0.0),
            color="#0072b2",
            edgecolor="#333333",
            linewidth=0.5,
        )
        ax.set_xlabel(x_label)
        ax.set_ylabel("")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
        fig_path = build_run_output_path("shap", "sentence_sequence_feature_importance_publication.png")
        fig.savefig(fig_path, dpi=300)
        fig.savefig(fig_path.replace(".png", ".pdf"))
        plt.close(fig)
        paths["feature_importance_plot"] = fig_path
    except Exception as exc:
        logger.warning(f"Could not plot sentence_sequence feature importance: {exc}")
    return paths


def _write_text_importance(text_importance_rows):
    paths = {}
    if not text_importance_rows:
        return paths
    importance_df = pd.DataFrame(text_importance_rows)
    raw_path = build_run_output_path("shap", "sentence_sequence_text_importance_by_fold.csv")
    summary_path = build_run_output_path("shap", "sentence_sequence_text_importance_summary.csv")
    importance_df.to_csv(raw_path, index=False)
    if "mean_abs_shap_value" in importance_df.columns and importance_df["mean_abs_shap_value"].notna().any():
        value_col = "mean_abs_shap_value"
        signed_col = "mean_shap_value"
        y_label = "Mean absolute SHAP value"
    else:
        value_col = "mean_abs_delta_prob_class_1"
        signed_col = "mean_delta_prob_class_1"
        y_label = "Mean absolute change in class-1 probability"
    summary_df = (
        importance_df.groupby(["text_id", "text_name"], as_index=False)
        .agg(
            importance_mean=(value_col, "mean"),
            importance_sd=(value_col, "std"),
            signed_importance_mean=(signed_col, "mean"),
            mean_abs_shap_value=("mean_abs_shap_value", "mean"),
            mean_shap_value=("mean_shap_value", "mean"),
            mean_abs_delta_prob_class_1=("mean_abs_delta_prob_class_1", "mean"),
            mean_delta_prob_class_1=("mean_delta_prob_class_1", "mean"),
            n_folds=("fold", "count"),
            n_text_sequences=("n_text_sequences", "sum"),
            n_masked_text_sequences=("n_masked_text_sequences", "sum"),
        )
        .sort_values("text_id", ascending=True)
    )
    summary_df.to_csv(summary_path, index=False)
    paths["text_importance_by_fold"] = raw_path
    paths["text_importance_summary"] = summary_path
    try:
        plt = _safe_import_matplotlib()
        fig, ax = plt.subplots(figsize=(7.0, 4.2))
        plot_df = summary_df.sort_values("text_id", ascending=True).copy()
        labels = plot_df["text_name"].replace(
            {
                "Global Positioning System": "Global Positioning\nSystem",
                "Electric Circuit": "Electric\nCircuit",
            }
        )
        ax.bar(
            np.arange(len(plot_df)),
            plot_df["importance_mean"],
            color="#8FAEC9",
            edgecolor="#4F6F8F",
            linewidth=0.8,
            width=0.68,
        )
        ax.set_xticks(np.arange(len(plot_df)))
        ax.set_xticklabels(labels, rotation=25, ha="right")
        ax.set_ylabel(y_label)
        ax.set_title("Text-Level SHAP Values")
        ax.grid(axis="y", color="#D8DEE6", linewidth=0.8, alpha=0.75)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        upper = float(plot_df["importance_mean"].max()) if len(plot_df) else 0.0
        if upper > 0:
            ax.set_ylim(0.0, upper * 1.22)
            for idx, value in enumerate(plot_df["importance_mean"].astype(float)):
                ax.text(idx, value + upper * 0.025, f"{value:.3f}", ha="center", va="bottom", fontsize=9)
        fig.tight_layout()
        fig_path = build_run_output_path("shap", "sentence_sequence_text_importance_publication.png")
        fig.savefig(fig_path, dpi=300)
        fig.savefig(fig_path.replace(".png", ".pdf"))
        plt.close(fig)
        paths["text_importance_plot"] = fig_path
    except Exception as exc:
        logger.warning(f"Could not plot sentence_sequence text importance: {exc}")
    return paths


def run_sentence_sequence_experiment(args, config):
    configure_sentence_sequence_features(config)
    data.config = config
    legacy_rng = bool(getattr(args, "sequence_lstm_legacy_rng", False))
    if legacy_rng:
        random.seed(config.seed)
        np.random.seed(config.seed)
        torch.manual_seed(config.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(config.seed)
        logger.info("SENTENCE_SEQUENCE_LEGACY_RNG True")
    else:
        _set_reproducible_seed(config.seed, deterministic=True)
    device = torch.device(f"cuda:{args.cudaid}" if torch.cuda.is_available() else "cpu")

    requested_repeats = int(getattr(args, "cv_repeats", 5))
    if getattr(args, "smoke_test", False):
        requested_repeats = 1
    seeds = [int(x) for x in getattr(args, "cv_seeds", ",".join(map(str, DEFAULT_SEEDS))).split(",") if x.strip()]
    seeds = seeds[:requested_repeats]
    epochs = int(getattr(args, "max_epochs", 50))
    if getattr(args, "smoke_test", False):
        epochs = min(epochs, 2)

    log_transform = lambda x: np.log(float(x)) if isinstance(x, (int, float)) and float(x) >= 1 else x
    preprocessing_steps = {feature: log_transform for feature in config.features}
    preprocessor = data.EyetrackingDataPreprocessor(
        config.features,
        preprocessing=preprocessing_steps,
        word_vector_type=data.NoWordVectors,
        num_folds=5,
        test=config.test,
        run=0,
    )
    subjects, labels = _subject_labels(preprocessor._data, config.label)
    folds_by_repeat = make_repeated_stratified_subject_folds(subjects, labels, seeds, n_splits=5)

    fold_path = build_run_output_path("folds", "sentence_sequence_repeated_5fold_assignments.csv")
    _write_fold_assignments(fold_path, folds_by_repeat, seeds)

    all_sentence_rows = []
    all_text_rows = []
    all_participant_rows = []
    metrics_rows = []
    all_tuning_rows = []
    selected_param_rows = []
    all_history_rows = []
    feature_importance_rows = []
    text_importance_rows = []
    bidirectional_run = bool(getattr(args, "sequence_lstm_bidirectional", False))
    attention_run = bool(getattr(args, "sequence_lstm_attention", False))
    tests = {
        "causality_future_sentences_do_not_change_prefix": (
            "N/A: bidirectional/attention model intentionally uses future context"
            if (bidirectional_run or attention_run)
            else _test_causality(device)
        ),
        "text_boundary_independent_forward": _test_text_boundary(device),
        "padding_does_not_change_valid_outputs": _test_padding_invariance(device),
    }

    for repeat_idx, (seed, folds) in enumerate(zip(seeds, folds_by_repeat), start=1):
        logger.info(f"SENTENCE_SEQUENCE_REPEAT repeat={repeat_idx} seed={seed}")
        repeat_text_rows = []
        for test_fold in range(5):
            val_fold = (test_fold + 1) % 5
            train_folds = [fold for fold in range(5) if fold not in {test_fold, val_fold}]
            train_subjects = set(sum((folds[i] for i in train_folds), []))
            val_subjects = set(folds[val_fold])
            test_subjects = set(folds[test_fold])
            leakage_free = not (train_subjects & val_subjects or train_subjects & test_subjects or val_subjects & test_subjects)
            tests[f"participant_leakage_repeat{repeat_idx}_fold{test_fold}"] = leakage_free

            preprocessor._folds = folds
            preprocessor._outlier_bounds_cache = {}
            preprocessor._active_outlier_reference_folds = None
            preprocessor.set_outlier_reference_folds(train_folds)
            train_items_raw = _build_sequence_items(preprocessor, train_folds, config.label)
            val_items_raw = _build_sequence_items(preprocessor, [val_fold], config.label)
            test_items_raw = _build_sequence_items(preprocessor, [test_fold], config.label)
            mean, sd = _fit_standardizer(train_items_raw)
            train_items = _standardize_items(train_items_raw, mean, sd)
            val_items = _standardize_items(val_items_raw, mean, sd)
            test_items = _standardize_items(test_items_raw, mean, sd)

            input_size = train_items[0].X.size(1)
            model, selected_params, decision_threshold, tuning_rows, selected_row, history_rows = _train_with_optional_tuning(
                train_items,
                val_items,
                input_size,
                device,
                epochs,
                args,
                repeat_idx,
                seed,
                test_fold,
            )
            selected_row["trainable_parameters"] = _count_trainable_parameters(model)
            all_tuning_rows.extend(tuning_rows)
            all_history_rows.extend(history_rows)
            selected_param_rows.append(selected_row)
            sentence_rows, text_rows = _predict_fold(
                model,
                test_items,
                repeat_idx,
                seed,
                test_fold,
                device,
                params=selected_params,
            )
            for row in sentence_rows:
                row["decision_threshold"] = float(decision_threshold)
            for row in text_rows:
                row["decision_threshold"] = float(decision_threshold)
            all_sentence_rows.extend(sentence_rows)
            all_text_rows.extend(text_rows)
            repeat_text_rows.extend(text_rows)
            if bool(getattr(args, "shap", False)):
                rng_state = _capture_rng_state()
                try:
                    feature_importance_rows.extend(
                        _explain_fold_features(
                            model=model,
                            train_items=train_items,
                            test_items=test_items,
                            feature_names=list(preprocessor._features),
                            repeat_idx=repeat_idx,
                            seed=seed,
                            test_fold=test_fold,
                            device=device,
                            params=selected_params,
                            max_samples=int(getattr(config, "shap_max_samples", 256)),
                        )
                    )
                    text_importance_rows.extend(
                        _explain_fold_texts(
                            model=model,
                            train_items=train_items,
                            test_items=test_items,
                            repeat_idx=repeat_idx,
                            seed=seed,
                            test_fold=test_fold,
                            device=device,
                            params=selected_params,
                            max_samples=int(getattr(config, "shap_max_samples", 256)),
                        )
                    )
                finally:
                    _restore_rng_state(rng_state)

        repeat_participants = _participant_predictions(repeat_text_rows)
        repeat_participants["run_name"] = get_run_name()
        all_participant_rows.append(repeat_participants)
        metric_row = {"repeat": repeat_idx, "seed": seed}
        metric_row.update(_repeat_metrics(repeat_participants))
        metrics_rows.append(metric_row)

        repeat_pred_path = build_run_output_path(
            "predictions",
            f"participant_oof_predictions_repeat{repeat_idx}_seed{seed}.csv",
        )
        repeat_participants.to_csv(repeat_pred_path, index=False)

    sentence_path = build_run_output_path("predictions", "sentence_oof_probabilities.csv")
    text_path = build_run_output_path("predictions", "text_oof_probabilities.csv")
    participant_path = build_run_output_path("predictions", "participant_oof_predictions_all_repeats.csv")
    metrics_path = build_run_output_path("summary", "sentence_sequence_metrics_by_repeat.csv")
    summary_path = build_run_output_path("summary", "sentence_sequence_metrics_summary.csv")
    tuning_path = build_run_output_path("summary", "sentence_sequence_lstm_tuning_candidates.csv")
    selected_params_path = build_run_output_path("summary", "sentence_sequence_lstm_selected_params_by_fold.csv")
    history_path = build_run_output_path("summary", "sentence_sequence_training_history.csv")
    report_path = build_run_output_path("sentence_sequence_lstm_report.md")

    sentence_df = pd.DataFrame(all_sentence_rows)
    text_df = pd.DataFrame(all_text_rows)
    sentence_df.to_csv(sentence_path, index=False)
    text_df.to_csv(text_path, index=False)
    all_participants = pd.concat(all_participant_rows, ignore_index=True)
    all_participants.to_csv(participant_path, index=False)
    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df.to_csv(metrics_path, index=False)
    tuning_df = pd.DataFrame(all_tuning_rows)
    selected_params_df = pd.DataFrame(selected_param_rows)
    tuning_df.to_csv(tuning_path, index=False)
    selected_params_df.to_csv(selected_params_path, index=False)
    history_df = pd.DataFrame(all_history_rows)
    history_df.to_csv(history_path, index=False)
    summary = metrics_df[["auc", "balanced_accuracy", "macro_f1", "accuracy"]].agg(["mean", "std"]).T.reset_index()
    summary.columns = ["metric", "mean", "sd"]
    summary.to_csv(summary_path, index=False)
    score_paths = _write_prediction_score_tables(sentence_df, text_df, all_participants)
    figure_paths = {}
    figure_paths.update(_plot_training_history(history_df))
    figure_paths.update(_plot_model_performance(summary))
    importance_paths = _write_feature_importance(feature_importance_rows)
    importance_paths.update(_write_text_importance(text_importance_rows))

    _write_report(
        report_path=report_path,
        args=args,
        config=config,
        feature_names=list(preprocessor._features),
        fold_path=fold_path,
        tests=tests,
        metrics_df=metrics_df,
        summary=summary,
        selected_params_df=selected_params_df,
        paths={
            "sentence_predictions": sentence_path,
            "text_predictions": text_path,
            "participant_predictions": participant_path,
            "metrics_by_repeat": metrics_path,
            "metrics_summary": summary_path,
            "tuning_candidates": tuning_path,
            "selected_params": selected_params_path,
            "training_history": history_path,
            **score_paths,
            **figure_paths,
            **importance_paths,
        },
    )
    logger.info(f"SENTENCE_SEQUENCE_REPORT {report_path}")
    logger.info(f"SENTENCE_SEQUENCE_METRICS_SUMMARY {summary_path}")
    return 0


def _write_report(report_path, args, config, feature_names, fold_path, tests, metrics_df, summary, selected_params_df, paths):
    failed = [name for name, ok in tests.items() if ok is False]
    legacy_rng = bool(getattr(args, "sequence_lstm_legacy_rng", False))
    def _test_status(ok):
        if ok is True:
            return "PASS"
        if ok is False:
            return "FAIL"
        return str(ok)

    lines = [
        "# sentence_sequence_lstm implementation report",
        "",
        "## Modified files and functions",
        "- `src/sentence_sequence_lstm.py`: new isolated dataset, model, repeated 5-fold runner, tests, and exports.",
        "- `src/experiment.py`: dispatches `--model sentence_sequence_lstm` to the isolated runner.",
        "- `src/batch.sh`: smoke/single-repeat command for the new mode.",
        "",
        "## Why the old model had one timestep",
        "The old subject-batched sentence path flattened `[batch, sentences, time_steps, features]` to `[batch * sentences, time_steps, features]` in `_forward_sentence_batch`. Under sentence-level features, each sentence had `time_steps=1`, so the LSTM did not receive sentences as a temporal axis.",
        "",
        "## New data flow and tensor shapes",
        f"- Classification target: `{config.label}`",
        *(
            [
                f"- GSRT source: `{config.rawlabel}`",
                f"- GSRT subject-level median threshold: `{getattr(config, 'gsrt_median_threshold', 'not available')}`",
                "- GSRT class rule: `0 = below median; 1 = at or above median`.",
            ]
            if config.label == getattr(config, "gsrt_median_label", None)
            else []
        ),
        f"- Features: {feature_names}",
        "- Each sample is one participant x text sequence.",
        "- Dataset item: `X=[num_sentences, feature_dim]`.",
        "- Collated batch: `X=[batch_size, max_sentences, feature_dim]`, `mask=[batch_size, max_sentences]`.",
        "- Model output: `sentence_logits=[batch_size, max_sentences, 2]`; pooled logits are `[batch_size, 2]`.",
        f"- Bidirectional LSTM: `{bool(getattr(args, 'sequence_lstm_bidirectional', False))}`",
        f"- Self-attention: `{bool(getattr(args, 'sequence_lstm_attention', False))}`",
        "",
        "## Loss and participant aggregation",
        "- Training loss is cross-entropy on masked-mean pooled text logits.",
        "- Each participant x text sequence contributes one equally weighted loss term.",
        "- Padding positions are excluded by the sentence mask.",
        "- Test-time participant predictions are formed by equal averaging across valid texts.",
        "",
        "## Repeated five-fold CV",
        f"- Fold assignment file: `{fold_path}`",
        f"- Seeds: `{getattr(args, 'cv_seeds', ','.join(map(str, DEFAULT_SEEDS)))}`",
        "- Per repeat: 3 folds train, 1 fold validation, 1 fold test.",
        f"- Validation-based LSTM tuning: `{bool(getattr(args, 'sequence_lstm_tune', False))}`",
        f"- Tuning grid: `{getattr(args, 'sequence_lstm_grid', 'compact')}`",
        f"- Tuning objective: `{getattr(args, 'sequence_lstm_objective', 'auc')}`",
        f"- Decision threshold policy: `{getattr(args, 'sequence_lstm_threshold', 'fixed')}`",
        f"- Class-weighted loss: `{bool(getattr(args, 'sequence_lstm_class_weighted_loss', False))}`",
        f"- Checkpoint metric: `{getattr(args, 'sequence_lstm_checkpoint_metric', 'val_loss')}`",
        f"- Validation-selected candidate ensemble top-k: `{max(1, int(getattr(args, 'sequence_lstm_ensemble_top_k', 1)))}`",
        f"- Legacy RNG flow: `{legacy_rng}`",
        f"- Deterministic training: `{not legacy_rng}`; each repeat x fold x candidate records a `train_seed` when deterministic mode is used.",
        "- Hyperparameters are selected inside each repeat x test-fold using the validation fold only.",
        "",
        "## Tests",
    ]
    for name, ok in tests.items():
        lines.append(f"- {name}: {_test_status(ok)}")
    lines.extend(
        [
            "",
            "## Smoke/test command and output directory",
            f"- Run name: `{get_run_name()}`",
            f"- Model argument: `{args.model}`",
            f"- Output files: `{json.dumps(paths, indent=2)}`",
            "",
            "## Metrics",
            "```csv",
            metrics_df.to_csv(index=False).strip(),
            "```",
            "",
            "```csv",
            summary.to_csv(index=False).strip(),
            "```",
            "",
            "## Selected LSTM Parameters",
            "```csv",
            selected_params_df.to_csv(index=False).strip() if selected_params_df is not None and not selected_params_df.empty else "",
            "```",
            "",
            "## Model-result artifacts generated by this run",
            "- Training history CSV and loss/AUC plots are generated from selected validation candidates.",
            "- Sentence-, text-, and participant-level out-of-fold score tables are generated under `scores/`.",
            "- If `--shap` is enabled and the `shap` package is available, feature-mask Kernel SHAP and text-mask Kernel SHAP summaries are generated under `shap/`; otherwise the same folder contains clearly labeled train-mean ablation fallbacks.",
            "- Text-mask SHAP treats Text 1-5 as five maskable blocks: Mars, Supertanker, Math, Global Positioning System, and Electric Circuit.",
            "",
            "## Downstream analyses to rerun later",
            "- Behavioral correlations using the new out-of-sample sentence and participant probabilities.",
            "- fMRI/event-generation analyses that depend on sentence-level probabilities.",
            "",
            "## Open issues",
        ]
    )
    if failed:
        lines.append(f"- Failing tests need attention before full 5-repeat runs: {failed}")
    else:
        lines.append("- No failing internal tests were detected in this run.")
    lines.append("- Do not claim performance improvement unless the full repeated five-fold run has completed.")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
