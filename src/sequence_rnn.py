import copy
import json
import random

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from baseline_common import (
    compute_metrics,
    log_split_diagnostics,
    prepare_sentence_level_aggregate,
    resolve_group_label,
    sanitize_eye_feature_names,
)

SEQUENCE_ORDER_COLUMNS = ["wn", "word_id", "IA_ID", "CURRENT_FIX_INDEX", "fixation_index", "TRIAL_INDEX"]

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


def prepare_sentence_level_sequences(data_df, config, logger):
    """
    Convert cleaned long-format eye-tracking dataframe into sentence-level sequences.

    Each sample is one (subj, text_id, sn).
    Each sequence consists only of eye-movement features.
    """
    feature_names = sanitize_eye_feature_names([f for f in config.features if f in data_df.columns], config, logger)
    logger.info(f"Sequence features used: {feature_names}")
    if not feature_names:
        raise ValueError("No usable eye-movement sequence features found")

    agg_df = prepare_sentence_level_aggregate(data_df, config, logger)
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
        y.append(resolve_group_label(group_df, config.label, sample_id, logger))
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


    class EyeCNNRNNNoText(nn.Module):
        """Sentence-level eye-movement-only CNN + RNN/GRU baseline."""
        def __init__(
            self,
            seq_input_dim,
            global_input_dim=0,
            num_classes=2,
            conv_channels=32,
            kernel_size=3,
            hidden_dim=64,
            rnn_type="gru",
            num_layers=1,
            dropout=0.3,
        ):
            super().__init__()
            padding = kernel_size // 2
            self.conv1 = nn.Conv1d(seq_input_dim, conv_channels, kernel_size=kernel_size, padding=padding)
            self.conv_activation = nn.ReLU()
            recurrent_dropout = dropout if num_layers > 1 else 0.0
            if rnn_type == "gru":
                self.rnn = nn.GRU(
                    input_size=conv_channels,
                    hidden_size=hidden_dim,
                    num_layers=num_layers,
                    batch_first=True,
                    dropout=recurrent_dropout,
                )
            else:
                self.rnn = nn.RNN(
                    input_size=conv_channels,
                    hidden_size=hidden_dim,
                    num_layers=num_layers,
                    batch_first=True,
                    nonlinearity="tanh",
                    dropout=recurrent_dropout,
                )
            self.dropout = nn.Dropout(dropout)
            head_input_dim = hidden_dim + global_input_dim
            self.classifier = nn.Sequential(
                nn.Linear(head_input_dim, 64),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(64, num_classes),
            )

        def forward(self, x_seq, lengths, x_global=None):
            conv_in = x_seq.transpose(1, 2)
            conv_out = self.conv_activation(self.conv1(conv_in)).transpose(1, 2)
            packed = nn.utils.rnn.pack_padded_sequence(conv_out, lengths.cpu(), batch_first=True, enforce_sorted=False)
            packed_out, _ = self.rnn(packed)
            rnn_out, _ = nn.utils.rnn.pad_packed_sequence(packed_out, batch_first=True)
            mask = (torch.arange(rnn_out.size(1), device=lengths.device)[None, :] < lengths[:, None]).unsqueeze(-1)
            masked_out = rnn_out * mask
            pooled = masked_out.sum(dim=1) / lengths.clamp(min=1).unsqueeze(1)
            pooled = self.dropout(pooled)
            if x_global is not None:
                pooled = torch.cat([pooled, x_global], dim=1)
            return self.classifier(pooled)
else:
    SequenceDataset = None
    collate_padded = None
    EyeCNNRNNNoText = None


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


def compute_class_weights(y_train, num_classes):
    counts = np.bincount(y_train, minlength=num_classes).astype(np.float32)
    counts[counts == 0] = 1.0
    return counts.sum() / (num_classes * counts)


def train_sequence_model(
    X_seq_train, X_global_train, y_train,
    X_seq_dev, X_global_dev, y_dev,
    params,
    num_classes,
    seed,
    logger,
):
    """Train a sentence-level CNN+RNN/GRU baseline using train/dev early stopping."""
    if not TORCH_AVAILABLE:
        raise ImportError("PyTorch is not installed in current environment")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    model = EyeCNNRNNNoText(
        seq_input_dim=X_seq_train[0].shape[1],
        global_input_dim=0 if X_global_train is None else X_global_train.shape[1],
        num_classes=num_classes,
        conv_channels=params.get("conv_channels", 32),
        kernel_size=params.get("kernel_size", 3),
        hidden_dim=params.get("hidden_dim", 64),
        rnn_type=params.get("rnn_type", "gru"),
        num_layers=params.get("num_layers", 1),
        dropout=params.get("dropout", 0.3),
    )
    optimizer = optim.Adam(model.parameters(), lr=params.get("lr", 1e-3), weight_decay=params.get("weight_decay", 1e-5))
    class_weights = torch.tensor(compute_class_weights(y_train, num_classes), dtype=torch.float32)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    train_loader = torch.utils.data.DataLoader(
        SequenceDataset(X_seq_train, X_global_train, y_train),
        batch_size=params.get("batch_size", 32),
        shuffle=True,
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
        dev_metrics = compute_metrics(y_dev, dev_pred, dev_score, num_classes, logger)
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


def get_sequence_param_grid(model_name):
    rnn_type = "gru" if model_name == "cnn_gru" else "rnn"
    return [
        {"conv_channels": 32, "kernel_size": 3, "hidden_dim": 32, "rnn_type": rnn_type, "dropout": 0.2, "lr": 1e-3, "batch_size": 32, "epochs": 40, "patience": 6},
        {"conv_channels": 32, "kernel_size": 3, "hidden_dim": 64, "rnn_type": rnn_type, "dropout": 0.3, "lr": 1e-3, "batch_size": 32, "epochs": 50, "patience": 6},
        {"conv_channels": 64, "kernel_size": 5, "hidden_dim": 128, "rnn_type": rnn_type, "dropout": 0.3, "lr": 5e-4, "batch_size": 16, "epochs": 60, "patience": 8},
    ]


def nested_cv_sequence(X_seq_list, X_global, y, subject_ids, folds, config, logger, param_grid, model_name):
    """Run subject-wise nested CV for the sentence-level CNN+RNN/GRU baseline."""
    if not TORCH_AVAILABLE:
        raise ImportError("PyTorch is not installed in current environment")

    fold_metrics = []
    best_params = []
    num_classes = max(int(np.max(y)) + 1, len(np.unique(y)))

    for i_test, _ in enumerate(folds):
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
                    param, num_classes, config.seed, logger,
                )
                y_pred, y_score = predict_sequence_model(model, X_seq_dev_scaled, X_global_dev_scaled)
                inner_scores.append(compute_metrics(y[dev_idx], y_pred, y_score, num_classes, logger)["f1_macro"])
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
        log_split_diagnostics(train_subjects, dev_subjects, test_subjects, y[train_idx], y[dev_idx], y[test_idx], f"[{model_name}] fold {i_test + 1}", logger)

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
            best_param, num_classes, config.seed, logger,
        )
        y_pred, y_score = predict_sequence_model(model, X_seq_test_scaled, X_global_test_scaled)
        metrics = compute_metrics(y[test_idx], y_pred, y_score, num_classes, logger)
        metrics["fold"] = i_test + 1
        metrics["best_params"] = json.dumps(best_param, ensure_ascii=False)
        fold_metrics.append(metrics)

    return fold_metrics, best_params
