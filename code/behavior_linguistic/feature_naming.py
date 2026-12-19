from __future__ import annotations

import re
from pathlib import Path

import pandas as pd


TIME_PREFIX_RE = re.compile(r"^t\d+[_| ]+")

ABBREVIATION_NOTES = {
    "IA": "Word",
    "TRIAL": "Sentence-level trial index/order",
    "TOH": "Tower of Hanoi",
    "ANT": "Attention Network Test",
    "LNS": "Letter-Number Sequencing",
    "GSRT": "Gray Silent Reading Test",
    "PPVT": "Peabody Picture Vocabulary Test",
}

FEATURE_LABEL_MAP = {
    "TRIAL_DWELL_TIME": "Sentence Dwell Time",
    "TRIAL_FIXATION_COUNT": "Sentence Fixation Count",
    # "TRIAL_IA_COUNT": "Sentence Word Count",
    # "TRIAL_INDEX": "Sentence Index",
    "IA_RUN_COUNT": "Word Run Count",
    "IA_DWELL_TIME": "Word Dwell Time",
    "IA_FIRST_FIXATION_DURATION": "Word First Fixation Duration",
    "IA_FIRST_FIXATION_TIME": "Word First Fixation Time",
    "IA_SECOND_FIXATION_DURATION": "Word Second Fixation Duration",
    "IA_SECOND_FIXATION_TIME": "Word Second Fixation Time",
    "IA_THIRD_FIXATION_DURATION": "Word Third Fixation Duration",
    "IA_THIRD_FIXATION_TIME": "Word Third Fixation Time",
    "IA_REGRESSION_IN_COUNT": "Word Regression-In Count",
    "IA_REGRESSION_OUT_COUNT": "Word Regression-Out Count",
    "IA_REGRESSION_PATH_DURATION": "Word Regression Path Duration",
    "Skip_Count": "Sentence Skip Count",
    "Count_Regress_Out": "Sentence Regression-Out Count",
    "Age": "Age",
    "ANT Alerting": "ANT Alerting",
    "ANT Orienting": "ANT Orienting",
    "ANT Conflict": "ANT Conflict",
    "LNS Weighted": "LNS Weighted Score",
    "GSRT Quotient": "GSRT Quotient",
    "PPVT Normed": "PPVT Standard Score",
    "Raven’s N Trials": "Raven's Number of Trials",
    "Raven's N Trials": "Raven's Number of Trials",
    "TOH RT": "TOH Reaction Time",
    "Astronomy": "Interest in Astronomy",
    "Engineer": "Interest in Engineering",
    "Environment": "Interest in Environment",
    "Math": "Interest in Math",
    "Physics": "Interest in Physics",
    "Technology": "Interest in Technology",
    "ANT Alerting_x": "ANT Alerting",
    "ANT Orienting_x": "ANT Orienting",
    "ANT Conflict_x": "ANT Conflict",
    "LNS Weighted_x": "LNS Weighted Score",
    "GSRT Quotient_x": "GSRT Quotient",
    "PPVT Normed_x": "PPVT Standard Score",
    "Raven’s N Trials_x": "Raven's Number of Trials",
    "TOH RT_x": "TOH Reaction Time",
    "Reading&voc(GSRT Quotient)": "GSRT Quotient",
}

EXCLUDED_NAMING_FEATURES = {"TRIAL_IA_COUNT", "TRIAL_INDEX"}


def strip_time_prefix(name: str) -> str:
    cleaned = str(name).replace("|", "_").replace(" ", "")
    return TIME_PREFIX_RE.sub("", cleaned)


def canonical_feature_name(name: str) -> str:
    name = strip_time_prefix(str(name))
    if name.endswith("_x") or name.endswith("_y"):
        return name[:-2]
    return name


def display_feature_name(name: str) -> str:
    raw = str(name)
    if raw in FEATURE_LABEL_MAP:
        return FEATURE_LABEL_MAP[raw]
    canonical = canonical_feature_name(raw)
    if canonical in FEATURE_LABEL_MAP:
        return FEATURE_LABEL_MAP[canonical]
    return canonical.replace("_", " ")


def abbreviation_note(name: str) -> str:
    key = str(name).upper()
    has_ia = key.startswith("IA_") or "_IA_" in key
    has_trial = "TRIAL" in key
    has_toh = "TOH" in key
    has_ant = key.startswith("ANT ") or "_ANT_" in key or "ANT " in key
    has_lns = key.startswith("LNS ") or "_LNS_" in key or "LNS " in key
    has_gsrt = "GSRT" in key
    has_ppvt = "PPVT" in key

    notes = []
    if has_ia:
        notes.append(f"IA={ABBREVIATION_NOTES['IA']}")
    if has_trial:
        notes.append(f"TRIAL={ABBREVIATION_NOTES['TRIAL']}")
    if has_toh:
        notes.append(f"TOH={ABBREVIATION_NOTES['TOH']}")
    if has_ant:
        notes.append(f"ANT={ABBREVIATION_NOTES['ANT']}")
    if has_lns:
        notes.append(f"LNS={ABBREVIATION_NOTES['LNS']}")
    if has_gsrt:
        notes.append(f"GSRT={ABBREVIATION_NOTES['GSRT']}")
    if has_ppvt:
        notes.append(f"PPVT={ABBREVIATION_NOTES['PPVT']}")
    return "; ".join(notes)


def export_mapping_table(path: Path, features: list[str]) -> pd.DataFrame:
    rows = []
    seen = set()
    for feature in features:
        if str(feature) in EXCLUDED_NAMING_FEATURES:
            continue
        if feature in seen:
            continue
        seen.add(feature)
        rows.append(
            {
                "original_variable": feature,
                "standardized_label": display_feature_name(feature),
                "abbreviation_note": abbreviation_note(feature),
            }
        )
    out_df = pd.DataFrame(rows).sort_values(["standardized_label", "original_variable"]).reset_index(drop=True)
    out_df.insert(0, "index", range(1, len(out_df) + 1))
    out_df.to_csv(path, index=False, encoding="utf-8-sig")
    return out_df
