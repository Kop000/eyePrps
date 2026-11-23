import logging
from typing import Tuple

import pandas as pd


logger = logging.getLogger("global_logger")


def build_subject_median_split(
    frame: pd.DataFrame,
    score_col: str,
    label_col: str,
) -> Tuple[pd.DataFrame, float, pd.DataFrame]:
    """Create a binary label from the median of one score per subject.

    Repeated eye-tracking rows must not give subjects with more observations
    extra weight. A subject's repeated score is therefore collapsed with its
    median first; the split threshold is then the median across subjects.
    Scores below the threshold are class 0 and scores at/above it are class 1.
    """
    required = {"subj", score_col}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise KeyError(f"Cannot build {label_col}; missing columns: {missing}")

    result = frame.copy()
    numeric_scores = pd.to_numeric(result[score_col], errors="coerce")
    valid = pd.DataFrame({"subj": result["subj"], "score": numeric_scores}).dropna()
    if valid.empty:
        raise ValueError(f"Cannot build {label_col}; '{score_col}' has no valid scores")

    unique_counts = valid.groupby("subj")["score"].nunique()
    inconsistent = unique_counts[unique_counts > 1]
    if not inconsistent.empty:
        logger.warning(
            f"{score_col} has multiple values for {len(inconsistent)} subjects; "
            "using each subject's median before the group split"
        )

    subject_table = (
        valid.groupby("subj", as_index=False)["score"]
        .median()
        .rename(columns={"score": score_col})
        .sort_values("subj")
        .reset_index(drop=True)
    )
    threshold = float(subject_table[score_col].median())
    subject_table[label_col] = (subject_table[score_col] >= threshold).astype(int)
    class_counts = subject_table[label_col].value_counts().sort_index().to_dict()
    if len(class_counts) != 2:
        raise ValueError(
            f"Median split for '{score_col}' produced {len(class_counts)} class(es): {class_counts}"
        )

    label_by_subject = subject_table.set_index("subj")[label_col]
    result[label_col] = result["subj"].map(label_by_subject)
    ties = int(subject_table[score_col].eq(threshold).sum())
    logger.info(
        f"GSRT median-split target: source='{score_col}', label='{label_col}', "
        f"subjects={len(subject_table)}, threshold={threshold:.6g}, "
        f"rule=0 if score < threshold else 1, class_counts={class_counts}, "
        f"subjects_at_threshold={ties}"
    )
    return result, threshold, subject_table
