#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Convert LSTM prediction results into fMRI events.tsv files and emit
subject-run quality statistics for matched predictions.
"""

import argparse
import math
import os
import re
import sys

import numpy as np
import pandas as pd
from tqdm import tqdm


def safe_read_table(filepath, desc="file"):
    """Read a CSV or Excel file with basic format handling."""
    try:
        lower = filepath.lower()
        if lower.endswith(".csv"):
            df = pd.read_csv(filepath)
        elif lower.endswith(".tsv"):
            df = pd.read_csv(filepath, sep="\t")
        elif lower.endswith(".xlsx"):
            df = pd.read_excel(filepath)
        elif lower.endswith(".xls"):
            df = pd.read_excel(filepath, engine="xlrd")
        else:
            raise ValueError(f"unsupported file format: {filepath}")

        print(f"   loaded {desc}: {filepath}")
        return df
    except Exception as e:
        raise ValueError(f"failed to read {desc}: {e}")


def extract_subject_number(subject_value):
    """Parse the raw numeric subject identifier from common export formats."""
    text = str(subject_value).strip()
    match = re.search(r"tensor\((\d+)", text)
    if match:
        return int(match.group(1))
    match = re.search(r"sub-(\d+)", text, re.IGNORECASE)
    if match:
        return int(match.group(1))
    match = re.search(r"(\d+)", text)
    if match and not re.fullmatch(r"[-+]?\d*\.?\d+", text):
        return int(match.group(1))
    try:
        return int(float(text))
    except Exception as exc:
        raise ValueError(f"cannot parse subject: {subject_value}") from exc


def collect_event_subject_numbers(events_dir):
    """Collect available numeric subject ids from events filenames under events_dir."""
    subject_nums = set()
    if not os.path.isdir(events_dir):
        return subject_nums
    for root, _, files in os.walk(events_dir):
        for name in files:
            if not (name.endswith(".tsv") and "events.tsv" in name):
                continue
            match = re.search(r"sub-(\d{2})", name)
            if match:
                subject_nums.add(int(match.group(1)))
    return subject_nums


def choose_subject_offset(raw_subject_nums, event_subject_nums):
    """Choose whether exported subject ids should be shifted by 52."""
    if not raw_subject_nums:
        return 52

    candidates = [52, 0]
    if not event_subject_nums:
        return 52 if min(raw_subject_nums) > 52 else 0

    best_offset = 52
    best_overlap = -1
    best_exact = -1
    for offset in candidates:
        normalized = {n - offset for n in raw_subject_nums}
        overlap = len(normalized & event_subject_nums)
        exact = sum(1 for n in raw_subject_nums if (n - offset) in event_subject_nums)
        if overlap > best_overlap or (overlap == best_overlap and exact > best_exact):
            best_offset = offset
            best_overlap = overlap
            best_exact = exact
    return best_offset


def format_subject_id(subject_num, offset):
    """Convert a raw numeric subject id to BIDS-style sub-XX using the chosen offset."""
    return f"sub-{int(subject_num - offset):02d}"


def parse_prediction(pred_str):
    """Parse a scalar L2 score from numeric / tensor-like prediction outputs."""
    try:
        if isinstance(pred_str, (int, float, np.integer, np.floating)):
            num = float(pred_str)
            return num if math.isfinite(num) else np.nan

        text = str(pred_str).strip()
        if not text:
            return np.nan

        bracket_match = re.search(r"\[([^\]]+)\]", text)
        if bracket_match:
            parts = re.findall(
                r"[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?",
                bracket_match.group(1),
            )
            nums = [float(x) for x in parts if math.isfinite(float(x))]
            if len(nums) >= 2:
                return float(nums[1])
            if len(nums) == 1:
                return float(nums[0])

        # Drop common tensor metadata so non-score numbers like cuda:0 or float32
        # are not mistaken for prediction values.
        text = re.sub(r"device\s*=\s*'[^']*'", "", text)
        text = re.sub(r'device\s*=\s*"[^"]*"', "", text)
        text = re.sub(r"dtype\s*=\s*[^,\)\]]+", "", text)
        text = re.sub(r"grad_fn\s*=\s*<[^>]*>", "", text)
        text = text.replace("\n", " ")

        nums = [
            float(x)
            for x in re.findall(r"[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?", text)
        ]
        nums = [x for x in nums if math.isfinite(x)]
        if not nums:
            return np.nan

        unit_interval = [x for x in nums if 0.0 <= x <= 1.0]
        if len(unit_interval) == 1:
            return float(unit_interval[0])
        if len(unit_interval) >= 2:
            return float(unit_interval[-1])
        return float(nums[-1])
    except Exception:
        pass
    return np.nan


def extract_run_id(filepath):
    """Parse run number from an events filename."""
    match = re.search(r"run-(\d+)", os.path.basename(filepath))
    if not match:
        return np.nan
    return int(match.group(1))

def normalize_sentence_key(sid_value, *, offset=0):
    """Normalize sentence_id to a comparable key (text_id, sentence_id) when possible."""
    sid_str = str(sid_value).strip()
    if sid_str.startswith("t.") and "." in sid_str[2:]:
        try:
            parts = sid_str.split(".")
            if len(parts) >= 3:
                return (int(parts[1]), int(parts[2]))
        except (ValueError, IndexError):
            return sid_str
    elif "." in sid_str:
        try:
            parts = sid_str.split(".")
            if len(parts) >= 2:
                return (int(parts[0]), int(parts[1]))
        except (ValueError, IndexError):
            return sid_str
    try:
        num = int(float(sid_str))
        return num + int(offset)
    except Exception:
        return sid_str


def normalize_events_sentence_key(sid_value):
    """Normalize events SentenceID to the last segment number (after the final dot)."""
    sid_str = str(sid_value).strip()
    if "." in sid_str:
        parts = [p for p in sid_str.split(".") if p != ""]
        if parts:
            try:
                return int(parts[-1])
            except Exception:
                return parts[-1]
    try:
        return int(float(sid_str))
    except Exception:
        return sid_str


def parse_run_id_value(run_value):
    """Parse run id from LSTM table values like 'run-1' or '1'."""
    if pd.isna(run_value):
        return np.nan
    text = str(run_value).strip()
    match = re.search(r"run[-_]?(\d+)", text, re.IGNORECASE)
    if match:
        return int(match.group(1))
    try:
        return int(float(text))
    except Exception:
        return np.nan


def process_lstm_predictions(lstm_file, output_dir, events_dir):
    """Build {subject_id: {text_id: {sentence_key: l2_score}}} mapping."""
    print("Parsing LSTM predictions...")

    df = safe_read_table(lstm_file, desc="LSTM prediction file")
    print(f"   rows: {len(df)} | columns: {list(df.columns)}")

    required_cols = ["subject", "prediction", "sentence_id"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"LSTM file missing required columns: {missing}; available: {list(df.columns)}")

    lower_map = {c.lower(): c for c in df.columns}
    text_col = lower_map.get("text_id")
    run_col = lower_map.get("run_id") or lower_map.get("run")
    if text_col is None and run_col is None:
        raise ValueError("LSTM file missing text/run column (expected 'text_id', 'run', or 'run_id').")

    print("   extracting subject ids...")
    df["subject_num_raw"] = df["subject"].apply(extract_subject_number)
    raw_subject_nums = sorted(set(df["subject_num_raw"].tolist()))
    event_subject_nums = sorted(collect_event_subject_numbers(events_dir))
    subject_offset = choose_subject_offset(raw_subject_nums, set(event_subject_nums))
    df["subject_id_num"] = df["subject_num_raw"].apply(lambda x: int(x - subject_offset))
    df["subject_id"] = df["subject_num_raw"].apply(lambda x: format_subject_id(x, subject_offset))
    print(f"   detected subject offset: {subject_offset}")
    if event_subject_nums:
        print(
            f"   events subjects: {len(event_subject_nums)} total | "
            f"sample: {event_subject_nums[:10]}"
        )
    sample_pairs = df[["subject", "subject_num_raw", "subject_id"]].drop_duplicates().head(10)
    print("   subject mapping samples:")
    for row in sample_pairs.itertuples(index=False):
        print(f"      raw={row.subject!r} -> num={int(row.subject_num_raw)} -> {row.subject_id}")

    print("   parsing L2 scores...")
    df["l2_score"] = df["prediction"].apply(parse_prediction)
    # Some all_cv exports include a text_id column but leave it empty; in that case
    # the `run` column carries the actual text identifier.
    source_col = run_col
    if text_col is not None:
        text_candidate = df[text_col].apply(parse_run_id_value)
        if text_candidate.notna().any():
            source_col = text_col
            df["text_id"] = text_candidate
        else:
            df["text_id"] = df[run_col].apply(parse_run_id_value)
    else:
        df["text_id"] = df[run_col].apply(parse_run_id_value)
    print(f"   text_id source column: {source_col}")
    df["sentence_key"] = df["sentence_id"].apply(lambda x: normalize_sentence_key(x, offset=1))

    valid_before = len(df)
    df = df.dropna(subset=["l2_score", "text_id"]).copy()
    df["l2_score"] = pd.to_numeric(df["l2_score"], errors="coerce")
    df = df.dropna(subset=["l2_score", "text_id"]).copy()
    print(f"   valid rows: {len(df)}/{valid_before} | range: [{df['l2_score'].min():.4f}, {df['l2_score'].max():.4f}]")
    if not df.empty:
        sample_pairs = df[["prediction", "l2_score"]].head(5)
        print("   prediction parsing samples:")
        for row in sample_pairs.itertuples(index=False):
            print(f"      raw={str(row.prediction)[:120]!r} -> l2={float(row.l2_score):.6f}")

    print("   building subject prediction map...")
    subject_map = {}
    for _, row in df.iterrows():
        subject_id = row["subject_id"]
        if subject_id not in subject_map:
            subject_map[subject_id] = {}
        text_id = int(row["text_id"])
        if text_id not in subject_map[subject_id]:
            subject_map[subject_id][text_id] = {}
        sentence_key = row["sentence_key"]
        subject_map[subject_id][text_id][sentence_key] = row["l2_score"]

    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "l2_scores_processed.csv")
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"   saved processed L2 scores: {output_path}")
    text_counts = df.groupby(["subject_id", "text_id"])["sentence_key"].count()
    print("   per subject/text prediction counts:")
    for (sid, tid), cnt in text_counts.items():
        print(f"      {sid} text-{int(tid)}: {int(cnt)} predictions")
    return subject_map


def lookup_score(run_scores, sid_value):
    """Resolve sentence id text into a prediction score within a run."""
    if not run_scores:
        return np.nan
    key = normalize_events_sentence_key(sid_value)
    if key in run_scores:
        return run_scores[key]
    sid_str = str(sid_value).strip()
    return run_scores.get(sid_str, np.nan)


def extract_text_id_from_sentence_id(sid_value):
    """Parse text_id from sentence ids like 't.01.02' or '01.02'."""
    sid_str = str(sid_value).strip()
    if sid_str.startswith("t.") and "." in sid_str[2:]:
        try:
            parts = sid_str.split(".")
            if len(parts) >= 3:
                return int(parts[1])
        except (ValueError, IndexError):
            return np.nan
    elif "." in sid_str:
        try:
            parts = sid_str.split(".")
            if len(parts) >= 2:
                return int(parts[0])
        except (ValueError, IndexError):
            return np.nan
    return np.nan


def resolve_eye_features(version, eye_features=None):
    """Resolve eye-tracking features from explicit CLI values or legacy presets."""
    if eye_features:
        features = []
        for item in eye_features:
            for part in str(item).split(","):
                part = part.strip()
                if part:
                    features.append(part)
        return features
    if version == "iaffd":
        return ["IA_FIRST_FIXATION_DURATION"]
    if version == "dwell":
        return ["TRIAL_DWELL_TIME"]
    return []


def aggregate_eye_feature(series, feature):
    vals = pd.to_numeric(series, errors="coerce").replace(-1, np.nan)
    valid = vals.dropna()
    if valid.empty:
        return np.nan
    sentence_level_features = {"Skip_Count", "Count_Regress_Out"}
    if feature.startswith("TRIAL_") or feature in sentence_level_features:
        return valid.iloc[0]
    return valid.mean()


def load_eye_modulation_map(eye_file, version, eye_features=None):
    """Load eye-tracking features and build {feature: {(subj, text_id, sn): value}} maps."""
    features = resolve_eye_features(version, eye_features)
    if not eye_file or not features:
        return {}, []
    if not os.path.exists(eye_file):
        raise FileNotFoundError(f"eye-tracking file does not exist: {eye_file}")

    df = pd.read_csv(eye_file)
    required = {"subj", "text_id", "sn"} | set(features)
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"eye-tracking file missing required columns: {sorted(missing)}")

    df = df.copy()
    df["subj"] = pd.to_numeric(df["subj"], errors="coerce")
    df["text_id"] = pd.to_numeric(df["text_id"], errors="coerce")
    df["sn"] = pd.to_numeric(df["sn"], errors="coerce")
    df = df.dropna(subset=["subj", "text_id", "sn"]).copy()
    df["subj"] = df["subj"].astype(int) - 52
    df["text_id"] = df["text_id"].astype(int)
    df["sn"] = df["sn"].astype(int)

    grouped = df[["subj", "text_id", "sn"]].drop_duplicates().copy()
    for feature in features:
        feature_grouped = (
            df.groupby(["subj", "text_id", "sn"], dropna=False)[feature]
            .apply(lambda x, feature=feature: aggregate_eye_feature(x, feature))
            .reset_index(name=feature)
        )
        grouped = grouped.merge(feature_grouped, on=["subj", "text_id", "sn"], how="left")

    # z-score normalization within each text_id (match L2score-style within-text standardization)
    def zscore_series(series):
        vals = pd.to_numeric(series, errors="coerce")
        mean_val = float(vals.mean()) if vals.notna().any() else np.nan
        std_val = float(vals.std(ddof=0)) if vals.notna().sum() >= 2 else np.nan
        if pd.notna(std_val) and std_val > 0:
            return (vals - mean_val) / std_val
        return vals - mean_val if pd.notna(mean_val) else vals

    eye_maps = {}
    for feature in features:
        grouped[feature] = grouped.groupby("text_id", dropna=False)[feature].transform(zscore_series)
        eye_maps[feature] = {
            (int(row["subj"]), int(row["text_id"]), int(row["sn"])): row[feature]
            for _, row in grouped.iterrows()
        }
        valid_count = int(grouped[feature].notna().sum())
        print(f"   loaded eye-tracking map ({feature}): {valid_count}/{len(grouped)} valid keys from {eye_file}")
    return eye_maps, features


def process_events_files(events_dir, l2_map, output_dir, eye_maps=None, eye_features=None, eye_version=None):
    """Process all events files, save new events, and export subject-run stats."""
    print("\nProcessing fMRI events files...")
    os.makedirs(output_dir, exist_ok=True)
    run_stats_rows = []
    qc_rows = []
    unmatched_rows = []
    eye_maps = eye_maps or {}
    eye_features = eye_features or []
    use_eye_modulation = bool(eye_maps) and bool(eye_features)
    if use_eye_modulation:
        feature_order_path = os.path.join(output_dir, "eye_modulation_feature_order.txt")
        with open(feature_order_path, "w", encoding="utf-8") as f:
            for idx, feature in enumerate(eye_features, start=2):
                f.write(f"modulation{idx}={feature}\n")
        print(f"   eye modulation feature order: {feature_order_path}")

    def append_qc_row(
        subject_id,
        run_id,
        events_path,
        status,
        reason,
        *,
        total_sentences=np.nan,
        kept_sentences=np.nan,
        matched_predictions=np.nan,
        missing_predictions=np.nan,
        raw_prediction_std=np.nan,
        raw_prediction_variance=np.nan,
        unique_score_count=np.nan,
        most_common_prediction_ratio=np.nan,
        filled_prediction_std=np.nan,
        filled_prediction_variance=np.nan,
        status_raw="",
        exclude_reason_raw="",
        status_transformed="",
        exclude_reason_transformed="",
        text_ids_in_events="",
        kept_text_ids="",
        modulation1_count=np.nan,
        modulation2_count=np.nan,
        eye_feature_names="",
        eye_modulation_counts="",
        modulation_mismatch=np.nan,
    ):
        qc_rows.append(
            {
                "subject_id": subject_id,
                "run_id": run_id,
                "events_file": os.path.relpath(events_path, events_dir) if events_path else "",
                "status": status,
                "exclude_reason": reason,
                "total_sentences": total_sentences,
                "kept_sentences": kept_sentences,
                "matched_predictions": matched_predictions,
                "missing_predictions": missing_predictions,
                "raw_prediction_std": raw_prediction_std,
                "raw_prediction_variance": raw_prediction_variance,
                "unique_score_count": unique_score_count,
                "most_common_prediction_ratio": most_common_prediction_ratio,
                "filled_prediction_std": filled_prediction_std,
                "filled_prediction_variance": filled_prediction_variance,
                "status_raw": status_raw,
                "exclude_reason_raw": exclude_reason_raw,
                "status_transformed": status_transformed,
                "exclude_reason_transformed": exclude_reason_transformed,
                "text_ids_in_events": text_ids_in_events,
                "kept_text_ids": kept_text_ids,
                "modulation1_count": modulation1_count,
                "modulation2_count": modulation2_count,
                "eye_feature_names": eye_feature_names,
                "eye_modulation_counts": eye_modulation_counts,
                "modulation_mismatch": modulation_mismatch,
            }
        )

    if not os.path.exists(events_dir):
        raise FileNotFoundError(f"events directory does not exist: {events_dir}")

    print(f"   searching directory: {events_dir}")

    events_files = []
    for root, dirs, files in os.walk(events_dir):
        for name in files:
            if ("events.tsv" in name and name.endswith(".tsv")) and "sub-" in name:
                full_path = os.path.join(root, name)
                events_files.append(full_path)
                print(f"      found: {os.path.relpath(full_path, events_dir)}")

    if not events_files:
        raise FileNotFoundError(f"no *_events.tsv files found under {events_dir}")

    print(f"   found {len(events_files)} events files")
    success_count = 0

    for events_path in tqdm(events_files, desc="processing events"):
        match = re.search(r"sub-(\d{2})", os.path.basename(events_path))
        if not match:
            tqdm.write(f"   skip: {os.path.basename(events_path)} (cannot parse subject id)")
            append_qc_row("unknown", np.nan, events_path, "excluded", "cannot_parse_subject_id")
            continue

        subj_id = f"sub-{match.group(1)}"
        run_id = extract_run_id(events_path)
        if subj_id not in l2_map:
            tqdm.write(f"   skip: {subj_id} (no L2 scores)")
            append_qc_row(subj_id, run_id, events_path, "excluded", "no_l2_scores")
            continue

        try:
            events = pd.read_csv(events_path, sep="\t")
        except Exception as e:
            tqdm.write(f"   read failed: {os.path.basename(events_path)} ({e})")
            append_qc_row(subj_id, run_id, events_path, "excluded", "read_failed")
            continue

        sentence_id_col = "SentenceID" if "SentenceID" in events.columns else None
        if sentence_id_col is None:
            tqdm.write(f"   skip: {subj_id} run-{run_id} (missing SentenceID column)")
            append_qc_row(subj_id, run_id, events_path, "excluded", "missing_sentence_id_column")
            continue

        events = events.rename(columns={sentence_id_col: "sentence_id"})
        raw_event_text_ids = sorted(
            {
                int(x)
                for x in events["sentence_id"].apply(extract_text_id_from_sentence_id).dropna().tolist()
            }
        )
        raw_event_text_ids_str = ",".join(str(x) for x in raw_event_text_ids)
        total_events = int(len(events))
        tqdm.write(f"   debug: {subj_id} run-{run_id} events rows before filter: {total_events}")
        events = events.dropna(subset=["sentence_id"]).copy()
        events = events.drop_duplicates(subset=["sentence_id"])
        events = events.dropna(subset=["SentenceRT"])
        events = events[events["SentenceRT"] != "."].copy()
        events["TRUEOnset"] = pd.to_numeric(events["TRUEOnset"], errors="coerce")
        events["TRUEOffset"] = pd.to_numeric(events["TRUEOffset"], errors="coerce")
        events["SentenceRT"] = pd.to_numeric(events["TRUEOffset"] - events["TRUEOnset"], errors="coerce")

        valid_rows = []
        modulation_scores = []
        eye_modulation_scores = {feature: [] for feature in eye_features}
        matched_row_mask = []
        raw_scores_per_row = []
        row_debug = []
        total_count = 0
        matched_count = 0
        missing_count = 0
        subject_scores = l2_map[subj_id]
        subj_num = int(subj_id.split("-")[1])

        for _, row in events.iterrows():
            sid_str = str(row["sentence_id"]).strip()
            total_count += 1
            text_id = extract_text_id_from_sentence_id(sid_str)
            run_scores = subject_scores.get(int(text_id), {}) if pd.notna(text_id) else {}
            score = lookup_score(run_scores, sid_str)
            sn_value = normalize_events_sentence_key(sid_str)
            if use_eye_modulation and pd.notna(text_id) and pd.notna(sn_value):
                eye_key = (subj_num, int(text_id), int(sn_value))
                eye_vals = {
                    feature: eye_maps.get(feature, {}).get(eye_key, np.nan)
                    for feature in eye_features
                }
            else:
                eye_vals = {feature: np.nan for feature in eye_features}

            if pd.isna(score):
                missing_count += 1
                valid_rows.append(row.copy())
                modulation_scores.append(0.0)
                if use_eye_modulation:
                    for feature in eye_features:
                        eye_modulation_scores[feature].append(eye_vals.get(feature, np.nan))
                matched_row_mask.append(False)
                raw_scores_per_row.append(np.nan)
                missing_eye_features = [
                    feature for feature, value in eye_vals.items() if pd.isna(value)
                ]
                row_debug.append(
                    {
                        "subject_id": subj_id,
                        "run_id": run_id,
                        "events_file": os.path.relpath(events_path, events_dir),
                        "sentence_id": sid_str,
                        "text_id": int(text_id) if pd.notna(text_id) else np.nan,
                        "sentence_key": sn_value,
                        "match_stage": "prediction_lookup",
                        "reason": "missing_prediction",
                        "eye_modulation_missing_features": ",".join(missing_eye_features),
                    }
                )
                continue

            score = pd.to_numeric(score, errors="coerce")
            if pd.isna(score):
                missing_count += 1
                valid_rows.append(row.copy())
                modulation_scores.append(0.0)
                if use_eye_modulation:
                    for feature in eye_features:
                        eye_modulation_scores[feature].append(eye_vals.get(feature, np.nan))
                matched_row_mask.append(False)
                raw_scores_per_row.append(np.nan)
                missing_eye_features = [
                    feature for feature, value in eye_vals.items() if pd.isna(value)
                ]
                row_debug.append(
                    {
                        "subject_id": subj_id,
                        "run_id": run_id,
                        "events_file": os.path.relpath(events_path, events_dir),
                        "sentence_id": sid_str,
                        "text_id": int(text_id) if pd.notna(text_id) else np.nan,
                        "sentence_key": sn_value,
                        "match_stage": "prediction_lookup",
                        "reason": "invalid_prediction_value",
                        "eye_modulation_missing_features": ",".join(missing_eye_features),
                    }
                )
                continue

            valid_rows.append(row.copy())
            modulation_scores.append(float(score))
            if use_eye_modulation:
                for feature in eye_features:
                    eye_modulation_scores[feature].append(eye_vals.get(feature, np.nan))
            matched_row_mask.append(True)
            raw_scores_per_row.append(float(score))
            missing_eye_features = [
                feature for feature, value in eye_vals.items() if pd.isna(value)
            ]
            row_debug.append(
                {
                    "subject_id": subj_id,
                    "run_id": run_id,
                    "events_file": os.path.relpath(events_path, events_dir),
                    "sentence_id": sid_str,
                    "text_id": int(text_id) if pd.notna(text_id) else np.nan,
                    "sentence_key": sn_value,
                    "match_stage": "prediction_lookup",
                    "reason": "matched_before_final_filters",
                    "eye_modulation_missing_features": ",".join(missing_eye_features),
                }
            )
            matched_count += 1

        events = pd.DataFrame(valid_rows).reset_index(drop=True)
        if use_eye_modulation:
            for feature_idx, feature in enumerate(eye_features, start=2):
                events[f"modulation{feature_idx}"] = pd.Series(
                    eye_modulation_scores[feature],
                    dtype="float64",
                )
        # Drop rows with missing onset or missing modulations (m1/m2) to keep counts aligned.
        base_mask = pd.Series(matched_row_mask, index=events.index)
        onset_col = None
        if "TRUEOnset" in events.columns:
            onset_col = "TRUEOnset"
        elif "onset" in events.columns:
            onset_col = "onset"
        if onset_col:
            onset_series = pd.to_numeric(events[onset_col], errors="coerce")
            base_mask &= onset_series.notna()
        if use_eye_modulation:
            for feature_idx, feature in enumerate(eye_features, start=2):
                mod_series = pd.Series(eye_modulation_scores[feature], dtype="float64")
                base_mask &= mod_series.notna()
            for feature_idx, feature in enumerate(eye_features, start=2):
                mod_series = pd.Series(eye_modulation_scores[feature], dtype="float64")
                eye_modulation_scores[feature] = mod_series.where(base_mask, np.nan).tolist()
                events[f"modulation{feature_idx}"] = pd.Series(
                    eye_modulation_scores[feature],
                    dtype="float64",
                )

        final_mask = base_mask.tolist()
        for idx, keep in enumerate(final_mask):
            if idx >= len(row_debug):
                break
            if not keep:
                current_reason = row_debug[idx]["reason"]
                if current_reason == "matched_before_final_filters":
                    reason = "dropped_missing_onset"
                    if use_eye_modulation:
                        missing_features = [
                            feature
                            for feature in eye_features
                            if idx < len(eye_modulation_scores[feature])
                            and pd.isna(eye_modulation_scores[feature][idx])
                        ]
                        if missing_features:
                            reason = "dropped_missing_eye_modulation"
                            row_debug[idx]["eye_modulation_missing_features"] = ",".join(missing_features)
                    row_debug[idx]["reason"] = reason
                    row_debug[idx]["match_stage"] = "final_filter"

        unmatched_rows.extend([row for row, keep in zip(row_debug, final_mask) if not keep])

        events = events[base_mask].reset_index(drop=True)
        matched_row_mask = [True] * len(events)
        matched_count = int(base_mask.sum())
        missing_count = int(total_count - matched_count)
        matched_events = events.copy()
        kept_text_ids = sorted(
            {
                int(x)
                for x in matched_events["sentence_id"].apply(extract_text_id_from_sentence_id).dropna().tolist()
            }
        )
        kept_text_ids_str = ",".join(str(x) for x in kept_text_ids)
        raw_scores = [v for v, keep in zip(raw_scores_per_row, base_mask.tolist()) if keep]
        raw_arr = np.array(raw_scores, dtype=float)
        unique_score_count = int(np.unique(raw_arr).size)
        most_common_count = int(pd.Series(raw_arr).value_counts().iloc[0]) if len(raw_arr) else 0
        most_common_ratio = (most_common_count / len(raw_arr)) if len(raw_arr) else np.nan
        raw_series = pd.Series(raw_arr, dtype="float64")
        raw_std = float(raw_series.std(ddof=1)) if len(raw_arr) >= 2 else np.nan
        raw_variance = float(raw_series.var(ddof=1)) if raw_series.notna().sum() >= 2 else np.nan
        tqdm.write(
            f"   debug: {subj_id} run-{run_id} matched {matched_count}/{total_count} "
            f"(missing {missing_count}), raw_std={raw_std}"
        )

        # Build transformed (rank -> z) scores for matched rows to evaluate transformed QC.
        if matched_count > 0:
            modulation_arr = np.array(raw_scores, dtype=float)
            rank_vals = pd.Series(modulation_arr).rank(method="average").to_numpy(dtype=float)
            if len(rank_vals) >= 2 and rank_vals.std() > 1e-6:
                z_vals = (rank_vals - rank_vals.mean()) / rank_vals.std()
            else:
                z_vals = rank_vals - rank_vals.mean()
            filled_scores_series = pd.Series(z_vals, dtype="float64")
            filled_std = float(filled_scores_series.std(ddof=1)) if filled_scores_series.notna().sum() >= 2 else np.nan
            filled_variance = float(filled_scores_series.var(ddof=1)) if filled_scores_series.notna().sum() >= 2 else np.nan
            filled_unique_count = int(np.unique(z_vals).size)
            filled_most_common_count = int(pd.Series(z_vals).value_counts().iloc[0]) if len(z_vals) else 0
            filled_most_common_ratio = (filled_most_common_count / len(z_vals)) if len(z_vals) else np.nan
        else:
            filled_scores_series = pd.Series(dtype="float64")
            filled_std = np.nan
            filled_variance = np.nan
            filled_unique_count = 0
            filled_most_common_ratio = np.nan

        def decide_exclusion(*, count, std_val, unique_count, most_common_ratio):
            if count < 5:
                return "excluded", "too_few_valid_sentences"
            if pd.notna(std_val) and std_val < 0.01:
                return "excluded", "prediction_std_lt_0_01"
            if unique_count < 5:
                return "excluded", "too_few_unique_prediction_values"
            if pd.notna(most_common_ratio) and most_common_ratio > 0.5:
                return "excluded", "most_common_prediction_ratio_gt_0_5"
            return "kept", "kept"

        mod1_count = int(matched_count)
        eye_counts = {
            feature: int(pd.Series(values, dtype="float64").notna().sum())
            for feature, values in eye_modulation_scores.items()
        }
        mod2_count = eye_counts.get(eye_features[0], 0) if use_eye_modulation else 0
        eye_feature_names = ",".join(eye_features) if use_eye_modulation else ""
        eye_modulation_counts = ";".join(
            f"{feature}:{count}" for feature, count in eye_counts.items()
        )
        modulation_mismatch = (
            any(count != mod1_count for count in eye_counts.values())
            if use_eye_modulation
            else False
        )

        status_raw, reason_raw = decide_exclusion(
            count=matched_count,
            std_val=raw_std,
            unique_count=unique_score_count,
            most_common_ratio=most_common_ratio,
        )
        status_transformed, reason_transformed = decide_exclusion(
            count=matched_count,
            std_val=filled_std,
            unique_count=filled_unique_count,
            most_common_ratio=filled_most_common_ratio,
        )

        if status_transformed == "excluded":
            if reason_transformed == "too_few_valid_sentences":
                tqdm.write(f"   skip: {subj_id} run-{run_id} (only {matched_count} valid sentences)")
            elif reason_transformed == "prediction_std_lt_0_01":
                tqdm.write(
                    f"   skip: {subj_id} run-{run_id} (transformed prediction std {filled_std:.4f} < 0.01)"
                )
            elif reason_transformed == "too_few_unique_prediction_values":
                tqdm.write(
                    f"   skip: {subj_id} run-{run_id} (only {filled_unique_count} unique transformed values)"
                )
            elif reason_transformed == "most_common_prediction_ratio_gt_0_5":
                tqdm.write(
                    f"   skip: {subj_id} run-{run_id} (most common transformed ratio {filled_most_common_ratio:.3f})"
                )
            append_qc_row(
                subj_id,
                run_id,
                events_path,
                "excluded",
                reason_transformed,
                total_sentences=total_count,
                kept_sentences=matched_count,
                matched_predictions=matched_count,
                missing_predictions=missing_count,
                raw_prediction_std=raw_std,
                raw_prediction_variance=raw_variance,
                unique_score_count=unique_score_count,
                most_common_prediction_ratio=most_common_ratio,
                filled_prediction_std=filled_std,
                filled_prediction_variance=filled_variance,
                status_raw=status_raw,
                exclude_reason_raw=reason_raw,
                status_transformed=status_transformed,
                exclude_reason_transformed=reason_transformed,
                text_ids_in_events=raw_event_text_ids_str,
                kept_text_ids=kept_text_ids_str,
                modulation1_count=mod1_count,
                modulation2_count=mod2_count,
                eye_feature_names=eye_feature_names,
                eye_modulation_counts=eye_modulation_counts,
                modulation_mismatch=modulation_mismatch,
            )
            continue

        modulation_series = pd.Series(0.0, index=events.index, dtype="float64")
        if matched_count > 0:
            valid_idx = [idx for idx, is_matched in enumerate(matched_row_mask) if is_matched]
            modulation_series.iloc[valid_idx] = filled_scores_series.to_numpy(dtype=float)

        events["modulation"] = modulation_series
        tqdm.write(
            f"   {subj_id} run-{run_id}: total {total_count}, matched {matched_count}, missing {missing_count}, kept {len(events)}"
        )
        append_qc_row(
            subj_id,
            run_id,
            events_path,
            "kept",
            "kept",
            total_sentences=total_count,
            kept_sentences=matched_count,
            matched_predictions=matched_count,
            missing_predictions=missing_count,
            raw_prediction_std=raw_std,
            raw_prediction_variance=raw_variance,
            unique_score_count=unique_score_count,
            most_common_prediction_ratio=most_common_ratio,
            filled_prediction_std=filled_std,
            filled_prediction_variance=filled_variance,
            status_raw=status_raw,
            exclude_reason_raw=reason_raw,
            status_transformed=status_transformed,
            exclude_reason_transformed=reason_transformed,
            text_ids_in_events=raw_event_text_ids_str,
            kept_text_ids=kept_text_ids_str,
            modulation1_count=mod1_count,
            modulation2_count=mod2_count,
            eye_feature_names=eye_feature_names,
            eye_modulation_counts=eye_modulation_counts,
            modulation_mismatch=modulation_mismatch,
        )

        raw_scores_series = pd.Series(raw_scores, dtype="float64")
        missing_ratio = float(missing_count / total_count) if total_count else np.nan
        raw_variance = float(raw_scores_series.var(ddof=1)) if raw_scores_series.notna().sum() >= 2 else np.nan
        filled_variance = float(filled_scores_series.var(ddof=1)) if filled_scores_series.notna().sum() >= 2 else np.nan
        filled_std = float(filled_scores_series.std(ddof=1)) if filled_scores_series.notna().sum() >= 2 else np.nan
        run_stats_rows.append(
            {
                "subject_id": subj_id,
                "run_id": run_id,
                "events_file": os.path.relpath(events_path, events_dir),
                "total_sentences": total_count,
                "matched_predictions": matched_count,
                "missing_predictions": missing_count,
                "missing_ratio": missing_ratio,
                "text_ids_in_events": raw_event_text_ids_str,
                "kept_text_ids": kept_text_ids_str,
                "unique_score_count": unique_score_count,
                "most_common_prediction_ratio": most_common_ratio,
                "raw_prediction_std": raw_std,
                "raw_prediction_variance": raw_variance,
                "filled_prediction_std": filled_std,
                "filled_prediction_variance": filled_variance,
                "filled_variance_lt_0_01": bool(pd.notna(filled_variance) and filled_variance < 0.01),
                "modulation1_count": mod1_count,
                "modulation2_count": mod2_count,
                "eye_feature_names": eye_feature_names,
                "eye_modulation_counts": eye_modulation_counts,
                "modulation_mismatch": modulation_mismatch,
            }
        )

        if "onset" not in events.columns and "TRUEOnset" in events.columns:
            events = events.rename(columns={"TRUEOnset": "onset"})
        if "duration" not in events.columns and "SentenceRT" in events.columns:
            events = events.rename(columns={"SentenceRT": "duration"})
        if "trial_type" not in events.columns:
            events["trial_type"] = "sentence"

        base_cols = ["onset", "duration", "trial_type", "sentence_id"]
        modulation_cols = [c for c in events.columns if c.startswith("modulation")]

        def modulation_sort_key(name):
            if name == "modulation":
                return (0, 0, name)
            match = re.match(r"modulation(\d+)$", name)
            if match:
                return (1, int(match.group(1)), name)
            return (2, 0, name)

        modulation_cols = sorted(modulation_cols, key=modulation_sort_key)
        keep_cols = base_cols + modulation_cols
        events = events[[c for c in keep_cols if c in events.columns]]

        rel_path = os.path.relpath(events_path, events_dir)
        new_path = os.path.join(output_dir, rel_path)
        os.makedirs(os.path.dirname(new_path), exist_ok=True)
        events.to_csv(new_path, sep="\t", index=False, encoding="utf-8")
        success_count += 1

    if run_stats_rows:
        run_stats_df = pd.DataFrame(run_stats_rows).sort_values(["subject_id", "run_id"], na_position="last")
        stats_path = os.path.join(output_dir, "subject_run_prediction_quality_stats.csv")
        run_stats_df.to_csv(stats_path, index=False, encoding="utf-8-sig")

        low_var_df = run_stats_df[run_stats_df["filled_variance_lt_0_01"]].copy()
        low_var_path = os.path.join(output_dir, "subject_run_prediction_low_variance_lt_0_01.csv")
        low_var_df.to_csv(low_var_path, index=False, encoding="utf-8-sig")

        print(f"   saved subject-run stats: {stats_path}")
        print(f"   saved low-variance subset: {low_var_path}")
        print(f"   mean missing ratio: {run_stats_df['missing_ratio'].mean():.4f}")
        print(f"   subject-run count with filled prediction variance < 0.01: {len(low_var_df)}/{len(run_stats_df)}")

    if unmatched_rows:
        unmatched_df = pd.DataFrame(unmatched_rows).sort_values(
            ["subject_id", "run_id", "text_id", "sentence_key"],
            na_position="last",
        )
        unmatched_path = os.path.join(output_dir, "unmatched_prediction_details.csv")
        unmatched_df.to_csv(unmatched_path, index=False, encoding="utf-8-sig")
        print(f"   saved unmatched prediction details: {unmatched_path}")

        summary_df = (
            unmatched_df.groupby(["subject_id", "run_id", "reason"], dropna=False)
            .size()
            .reset_index(name="count")
            .sort_values(["subject_id", "run_id", "count"], ascending=[True, True, False])
        )
        summary_path = os.path.join(output_dir, "unmatched_prediction_reason_summary.csv")
        summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")
        print(f"   saved unmatched reason summary: {summary_path}")

    if qc_rows:
        qc_df = pd.DataFrame(qc_rows).sort_values(["subject_id", "run_id"], na_position="last")
        qc_path = os.path.join(output_dir, "subject_run_qc_summary.csv")
        qc_df.to_csv(qc_path, index=False, encoding="utf-8-sig")

        kept_qc_df = qc_df[qc_df["status_transformed"] == "kept"].copy()
        excluded_qc_df = qc_df[qc_df["status_transformed"] == "excluded"].copy()

        per_subject_rows = []
        for subject_id, subject_df in qc_df.groupby("subject_id", dropna=False):
            kept_df = subject_df[subject_df["status_transformed"] == "kept"]
            excluded_df = subject_df[subject_df["status_transformed"] == "excluded"]
            reason_counts = excluded_df["exclude_reason_transformed"].value_counts()
            run_text_pairs = []
            for row in subject_df[["run_id", "text_ids_in_events"]].sort_values("run_id", na_position="last").itertuples(index=False):
                if pd.notna(row.run_id):
                    run_text_pairs.append(f"run-{int(row.run_id)}:{str(row.text_ids_in_events)}")
            per_subject_rows.append(
                {
                    "subject_id": subject_id,
                    "total_runs_found": int(len(subject_df)),
                    "valid_runs_kept": int(len(kept_df)),
                    "excluded_runs": int(len(excluded_df)),
                    "kept_run_ids": ",".join(f"run-{int(x)}" for x in kept_df["run_id"].dropna().tolist()),
                    "kept_sentences_per_run": ",".join(
                        f"run-{int(row.run_id)}:{int(row.kept_sentences)}"
                        for row in kept_df[["run_id", "kept_sentences"]].itertuples(index=False)
                        if pd.notna(row.run_id) and pd.notna(row.kept_sentences)
                    ),
                    "run_text_ids_from_events": "; ".join(run_text_pairs),
                    "excluded_reason_breakdown": "; ".join(
                        f"{reason}:{count}" for reason, count in reason_counts.items()
                    ),
                }
            )

        per_subject_df = pd.DataFrame(per_subject_rows).sort_values("subject_id")
        per_subject_path = os.path.join(output_dir, "subject_level_qc_summary.csv")
        per_subject_df.to_csv(per_subject_path, index=False, encoding="utf-8-sig")

        overall_summary_df = pd.DataFrame(
            [
                {
                    "total_subjects_found": int(qc_df["subject_id"].nunique(dropna=True)),
                    "subjects_with_valid_runs": int(per_subject_df[per_subject_df["valid_runs_kept"] > 0]["subject_id"].nunique()),
                    "total_runs_found": int(len(qc_df)),
                    "valid_runs_kept": int(len(kept_qc_df)),
                    "excluded_runs": int(len(excluded_qc_df)),
                    "mean_kept_sentences_per_valid_run": float(kept_qc_df["kept_sentences"].mean())
                    if not kept_qc_df.empty
                    else np.nan,
                    "excluded_reason_breakdown": "; ".join(
                        f"{reason}:{count}"
                        for reason, count in excluded_qc_df["exclude_reason_transformed"].value_counts().items()
                    ),
                }
            ]
        )
        overall_summary_path = os.path.join(output_dir, "group_analysis_qc_summary.csv")
        overall_summary_df.to_csv(overall_summary_path, index=False, encoding="utf-8-sig")

        print(f"   saved run-level QC summary: {qc_path}")
        print(f"   saved subject-level QC summary: {per_subject_path}")
        print(f"   saved group-analysis QC summary: {overall_summary_path}")
        if not overall_summary_df.empty:
            summary_row = overall_summary_df.iloc[0]
            print(
                "   final group analysis inclusion: "
                f"{int(summary_row['subjects_with_valid_runs'])} subjects, "
                f"{int(summary_row['valid_runs_kept'])} runs"
            )
        if "modulation_mismatch" in qc_df.columns:
            mismatch_count = int(qc_df["modulation_mismatch"].fillna(False).sum())
            print(f"   modulation count mismatches: {mismatch_count}/{len(qc_df)} runs")

    print(f"\nDone! Processed {success_count}/{len(events_files)} files successfully")
    print(f"   output directory: {output_dir}")
    return success_count


def main():
    parser = argparse.ArgumentParser(description="Convert LSTM predictions to fMRI events.tsv files")
    parser.add_argument("--lstm_file", required=True, help="LSTM prediction table path (.csv, .tsv, .xlsx, or .xls)")
    parser.add_argument("--events_dir", required=True, help="BIDS directory containing sub-*/func/*_events.tsv")
    parser.add_argument("--output_dir", default="processed_events", help="output directory for processed events")
    parser.add_argument("--l2_scores_dir", default="l2_scores", help="output directory for processed L2 scores")
    parser.add_argument(
        "--eye_file",
        default="analysis/results/cv_predictions/eyetracking_cleaned_run_0.csv",
        help="eye-tracking CSV used to add eye-movement parametric modulators",
    )
    parser.add_argument(
        "--mod_version",
        choices=["iaffd", "dwell", "none"],
        default="iaffd",
        help="backward-compatible preset: iaffd=IA_FIRST_FIXATION_DURATION, dwell=TRIAL_DWELL_TIME, none=no preset",
    )
    parser.add_argument(
        "--eye_features",
        nargs="+",
        default=None,
        help=(
            "eye-tracking feature column(s) to use. Overrides --mod_version. "
            "Example: --eye_features TRIAL_DWELL_TIME TRIAL_FIXATION_COUNT"
        ),
    )
    args = parser.parse_args()

    if not os.path.exists(args.lstm_file):
        print(f"LSTM file does not exist: {args.lstm_file}")
        sys.exit(1)
    if not os.path.isdir(args.events_dir):
        print(f"events directory does not exist: {args.events_dir}")
        sys.exit(1)

    print("=" * 60)
    print("LSTM predictions -> fMRI events.tsv converter")
    print("=" * 60)

    try:
        l2_map = process_lstm_predictions(args.lstm_file, args.l2_scores_dir, args.events_dir)
    except Exception as e:
        print(f"\nLSTM processing failed: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)

    try:
        eye_maps, eye_features = load_eye_modulation_map(
            args.eye_file,
            args.mod_version,
            args.eye_features,
        )
        success = process_events_files(
            args.events_dir,
            l2_map,
            args.output_dir,
            eye_maps=eye_maps,
            eye_features=eye_features,
            eye_version=args.mod_version,
        )
        if success == 0:
            print("\nNo events files were processed successfully.")
            sys.exit(1)
    except Exception as e:
        print(f"\nEvent processing failed: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)

    print("\n" + "=" * 60)
    print("Conversion finished")
    print("=" * 60)
    print(f"Processed events output: {args.output_dir}")
    print(f"Processed L2 scores output: {args.l2_scores_dir}")


if __name__ == "__main__":
    main()
