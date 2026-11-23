import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize


SUSPICIOUS_TEXT_FEATURE_TOKENS = ("word", "text", "sentence", "paragraph", "token", "embedding", "bert", "roberta")


def sanitize_eye_feature_names(candidate_features, config, logger):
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


def resolve_group_label(group_df, label_col, sample_id, logger):
    """Resolve a single label for one grouped sample with warnings on conflicts."""
    label_series = pd.to_numeric(group_df[label_col], errors="coerce").dropna()
    if label_series.empty:
        raise ValueError(f"Sample {sample_id} has no valid label in column {label_col}")
    unique_labels = label_series.unique()
    if len(unique_labels) == 1:
        return int(unique_labels[0])
    logger.warning(f"Non-unique labels found for sample {sample_id}: {unique_labels.tolist()}")
    mode_values = label_series.mode(dropna=True)
    if len(mode_values) == 1:
        return int(mode_values.iloc[0])
    return int(label_series.iloc[0])


def prepare_sentence_level_aggregate(data_df, config, logger):
    """
    Build sentence-level aggregate eye-movement features.

    Each sample is one (subj, text_id, sn).
    Only eye-movement features are used.
    """
    group_cols = ["subj", "text_id", "sn"]
    missing_cols = [c for c in group_cols if c not in data_df.columns]
    if missing_cols:
        raise KeyError(f"Sentence-level aggregate requires columns: {missing_cols}")

    feature_names = sanitize_eye_feature_names([f for f in config.features if f in data_df.columns], config, logger)
    logger.info(f"Global aggregate features used: {feature_names}")
    if not feature_names:
        raise ValueError("No usable eye-movement features found for sentence-level aggregation")

    rows = []
    grouped = data_df.groupby(group_cols, sort=False, dropna=False)
    for sample_id, group_df in grouped:
        row = {"subj": sample_id[0], "text_id": sample_id[1], "sn": sample_id[2]}
        row["label"] = resolve_group_label(group_df, config.label, sample_id, logger)
        for feature in feature_names:
            values = pd.to_numeric(group_df[feature], errors="coerce")
            row[f"{feature}_mean"] = float(values.mean()) if values.notna().any() else np.nan
            row[f"{feature}_std"] = float(values.std()) if values.notna().any() else np.nan
            row[f"{feature}_min"] = float(values.min()) if values.notna().any() else np.nan
            row[f"{feature}_max"] = float(values.max()) if values.notna().any() else np.nan
            row[f"{feature}_count"] = int(values.notna().sum())
        rows.append(row)
    return pd.DataFrame(rows)


def prepare_subject_level_aggregate(data_df, config, logger):
    """Build subject-level aggregate eye-movement features using only config.features."""
    feature_names = sanitize_eye_feature_names([f for f in config.features if f in data_df.columns], config, logger)
    logger.info(f"Global aggregate features used: {feature_names}")
    rows = []
    grouped = data_df.groupby("subj", sort=False, dropna=False)
    for subj, group_df in grouped:
        row = {"subj": subj, "label": resolve_group_label(group_df, config.label, ("subj", subj), logger)}
        for feature in feature_names:
            values = pd.to_numeric(group_df[feature], errors="coerce")
            row[f"{feature}_mean"] = float(values.mean()) if values.notna().any() else np.nan
            row[f"{feature}_std"] = float(values.std()) if values.notna().any() else np.nan
            row[f"{feature}_min"] = float(values.min()) if values.notna().any() else np.nan
            row[f"{feature}_max"] = float(values.max()) if values.notna().any() else np.nan
            row[f"{feature}_count"] = int(values.notna().sum())
        rows.append(row)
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


def compute_auc_binary_or_multiclass(y_true, y_score, num_classes, logger):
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


def compute_metrics(y_true, y_pred, y_score, num_classes, logger):
    """Compute a unified metric dictionary for all baselines."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "auc_macro": compute_auc_binary_or_multiclass(y_true, y_score, num_classes, logger),
    }


def log_split_diagnostics(train_subjects, dev_subjects, test_subjects, y_train, y_dev, y_test, prefix, logger):
    """Log fold sizes and check subject leakage explicitly."""
    assert set(train_subjects).isdisjoint(set(test_subjects))
    assert set(train_subjects).isdisjoint(set(dev_subjects))
    assert set(dev_subjects).isdisjoint(set(test_subjects))
    logger.info(f"{prefix} subjects train/dev/test = {len(train_subjects)}/{len(dev_subjects)}/{len(test_subjects)}")
    logger.info(f"{prefix} samples train/dev/test = {len(y_train)}/{len(y_dev)}/{len(y_test)}")
    logger.info(
        f"{prefix} label distribution train={pd.Series(y_train).value_counts().to_dict()} "
        f"dev={pd.Series(y_dev).value_counts().to_dict()} "
        f"test={pd.Series(y_test).value_counts().to_dict()}"
    )


def fold_metrics_to_summary(fold_metrics, label_name, model_name):
    """Aggregate fold metrics into mean/std summary rows."""
    df = pd.DataFrame(fold_metrics)
    summary = {"label": label_name, "model": model_name}
    metric_cols = ["accuracy", "balanced_accuracy", "precision_macro", "recall_macro", "f1_macro", "auc_macro"]
    for metric in metric_cols:
        summary[f"{metric}_mean"] = float(df[metric].mean())
        summary[f"{metric}_std"] = float(df[metric].std(ddof=0))
    return summary


def save_structured_outputs(output_dir, label_name, model_name, fold_metrics, best_params, sample_level, logger):
    """Save fold metrics, summary metrics, and best params."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fold_df = pd.DataFrame(fold_metrics)
    fold_df.insert(0, "model", model_name)
    fold_df.insert(0, "label", label_name)
    summary_df = pd.DataFrame([fold_metrics_to_summary(fold_metrics, label_name, model_name)])

    fold_metrics_path = output_dir / "fold_metrics.csv"
    metrics_summary_path = output_dir / "metrics_summary.csv"
    best_params_path = output_dir / "best_params.json"
    fold_df.to_csv(fold_metrics_path, index=False)
    summary_df.to_csv(metrics_summary_path, index=False)
    with open(best_params_path, "w", encoding="utf-8") as f:
        json.dump(
            {"label": label_name, "model": model_name, "sample_level": sample_level, "best_params": best_params},
            f,
            indent=2,
            ensure_ascii=False,
        )
    logger.info(f"Saved structured outputs to {output_dir}")
    return fold_metrics_path, metrics_summary_path, best_params_path
