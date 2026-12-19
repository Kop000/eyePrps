"""
Raw LHQ Aggregate Scores
- Raw output keeps the original fixed-slot definitions.
- Relaxed output uses label-driven slot mapping across 5.x/11.x/14.x/15.x.
- Relaxed output also keeps the AoA/YoU corrections used in aggregateScore.py.
"""

import os
import pandas as pd
import numpy as np

INPUT_FILE  = r"correct_analysis\data\L2_Adults_LHQComplete.csv"
OUTPUT_FILE = r"correct_analysis\data\aggregate\raw_aggregate_scores.tsv"
OUTPUT_FILE_RELAXED = r"correct_analysis\data\aggregate\raw_aggregate_scores_relaxed.tsv"

_sep = "\t" if str(INPUT_FILE).lower().endswith(".tsv") else ","
df = pd.read_csv(INPUT_FILE, sep=_sep, dtype=str)

_out_dir = os.path.dirname(OUTPUT_FILE)
if _out_dir:
    os.makedirs(_out_dir, exist_ok=True)

AGE_COL             = "1. Age"
ID_COL              = "Participant ID"
OPENNEURO_COL       = "OpenNeuroID"
L1_NAME_COL         = "5.1 Native lanaguage: Language 1"
L2_NAME_COL         = "5.2 Language 2"
L3_NAME_COL         = "5.3 Language 3"
LANG_LABEL_COL      = "11.1 [Rating for current ability] Language 1"
LANG_LABEL_COL_L2   = "11.2 [Rating for current ability] Language 2"
LANG_LABEL_COL_L3   = "11.3 [Rating for current ability] Language 3"
HOURS_LANG_LABEL_L1 = "14.1 [Hours per day spent on the different activities] Language 1"
HOURS_LANG_LABEL_L2 = "14.2 [Hours per day spent on the different activities] Language 2"
HOURS_LANG_LABEL_L3 = "14.3 [Hours per day spent on the different activities] Language 3"
TALK_LANG_LABEL_L1  = "15.1 [Hours per day spent on talking with different group of people] Language 1"
TALK_LANG_LABEL_L2  = "15.2 [Hours per day spent on talking with different group of people] Language 2"
TALK_LANG_LABEL_L3  = "15.3 [Hours per day spent on talking with different group of people] Language 3"
YOU_L1_COL          = "5.1 Years of using language 1"
YOU_L2_COL          = "5.2 Years of using language 2"
YOU_L3_COL          = "5.3 Years of using language 3"

PROF_L1 = {
    "R": "11.1 Reading (7-point Likert scale from [very poor] to [native-like])",
    "L": "11.1 Listening (7-point Likert scale from [very poor] to [native-like])",
    "W": "11.1 Writing (7-point Likert scale from [very poor] to [native-like])",
    "S": "11.1 Speaking (7-point Likert scale from [very poor] to [native-like])",
}
PROF_L2 = {
    "R": "11.2 Reading (7-point Likert scale from [very poor] to [native-like])",
    "L": "11.2 Listening (7-point Likert scale from [very poor] to [native-like])",
    "W": "11.2 Writing (7-point Likert scale from [very poor] to [native-like])",
    "S": "11.2 Speaking (7-point Likert scale from [very poor] to [native-like])",
}
PROF_L3 = {
    "R": "11.3 Reading (7-point Likert scale from [very poor] to [native-like])",
    "L": "11.3 Listening (7-point Likert scale from [very poor] to [native-like])",
    "W": "11.3 Writing (7-point Likert scale from [very poor] to [native-like])",
    "S": "11.3 Speaking (7-point Likert scale from [very poor] to [native-like])",
}
HOURS_L1 = {
    "tv":        "14.1 Watching television\t",
    "radio":     "14.1 Listening to radio",
    "read_fun":  "14.1 Reading for fun",
    "read_work": "14.1 Reading for school/work",
    "write_fr":  "14.1 Writing emails to friends",
    "write_wk":  "14.1 Writing for school/work",
    "fam":       "15.1 With family",
    "friends":   "15.1 With friends",
    "class":     "15.1 With classmates",
    "cowork":    "15.1 With coworkers",
}
HOURS_L2 = {
    "tv":        "14.2 Watching television\t",
    "radio":     "14.2 Listening to radio",
    "read_fun":  "14.2 Reading for fun",
    "read_work": "14.2 Reading for school/work",
    "write_fr":  "14.2 Writing emails to friends",
    "write_wk":  "14.2 Writing for school/work",
    "fam":       "15.2 With family",
    "friends":   "15.2 With friends",
    "class":     "15.2 With classmates",
    "cowork":    "15.2 With coworkers",
}
HOURS_L3 = {
    "tv":        "14.3 Watching television\t",
    "radio":     "14.3 Listening to radio",
    "read_fun":  "14.3 Reading for fun",
    "read_work": "14.3 Reading for school/work",
    "write_fr":  "14.3 Writing emails to friends",
    "write_wk":  "14.3 Writing for school/work",
    "fam":       "15.3 With family",
    "friends":   "15.3 With friends",
    "class":     "15.3 With classmates",
    "cowork":    "15.3 With coworkers",
}
IMMERSION_L1 = {
    "aoa_R": "5.1 Age of starting using language 1 in reading",
    "aoa_L": "5.1 Age of starting using language 1 in listening",
    "aoa_W": "5.1 Age of starting using language 1 in writing",
    "aoa_S": "5.1 Age of starting using language 1 in speaking",
    "you":   YOU_L1_COL,
}
IMMERSION_L2 = {
    "aoa_R": "5.2 Age of starting using language 2 in reading",
    "aoa_L": "5.2 Age of starting using language 2 in listening",
    "aoa_W": "5.2 Age of starting using language 2 in writing",
    "aoa_S": "5.2 Age of starting using language 2 in speaking",
    "you":   YOU_L2_COL,
}
IMMERSION_L3 = {
    "aoa_R": "5.3 Age of starting using language 3 in reading",
    "aoa_L": "5.3 Age of starting using language 3 in listening",
    "aoa_W": "5.3 Age of starting using language 3 in writing",
    "aoa_S": "5.3 Age of starting using language 3 in speaking",
    "you":   YOU_L3_COL,
}

WEIGHTS = {"R": 0.25, "L": 0.25, "W": 0.25, "S": 0.25}
K = 16.0

def to_num(series):
    return pd.to_numeric(series, errors="coerce")

def norm_lang(val):
    s = str(val).strip().lower()
    if s == "" or s == "nan":
        return None
    if "english" in s:
        return "english"
    if "chinese" in s or "mandarin" in s:
        return "chinese"
    return None

def lang_slot_multi(series_list, target):
    out = np.zeros(len(series_list[0]), dtype=int)
    for idx, series in enumerate(series_list, start=1):
        labels = series.apply(norm_lang)
        out = np.where((out == 0) & (labels == target), idx, out)
    return out

def pick_by_slot(slot_arr, d, cols):
    out = pd.Series(np.nan, index=d.index, dtype="float64")
    for idx, col in enumerate(cols, start=1):
        out = out.where(slot_arr != idx, to_num(d[col]))
    return out

def compute_proficiency(d, prof_cols):
    score = pd.Series(0.0, index=d.index)
    for skill, col in prof_cols.items():
        score += WEIGHTS[skill] * (to_num(d[col]) / 7.0)
    return score

def compute_immersion(d, imm_cols, age_col):
    age   = to_num(d[age_col])
    you   = to_num(d[imm_cols["you"]])
    score = pd.Series(0.0, index=d.index)
    for skill, aoa_key in [("R","aoa_R"),("L","aoa_L"),("W","aoa_W"),("S","aoa_S")]:
        aoa  = to_num(d[imm_cols[aoa_key]])
        term = 0.5 * (1 - aoa / age) + 0.5 * (you / age)
        score += WEIGHTS[skill] * term
    return score.clip(0, None)

def compute_dominance(d, prof_cols, hour_cols):
    H = {}
    H["L"] = to_num(d[hour_cols["tv"]]) + to_num(d[hour_cols["radio"]])
    H["R"] = to_num(d[hour_cols["read_fun"]]) + to_num(d[hour_cols["read_work"]])
    H["W"] = to_num(d[hour_cols["write_fr"]]) + to_num(d[hour_cols["write_wk"]])
    H["S"] = (to_num(d[hour_cols["fam"]]) + to_num(d[hour_cols["friends"]]) +
              to_num(d[hour_cols["class"]]) + to_num(d[hour_cols["cowork"]]))
    score = pd.Series(0.0, index=d.index)
    for skill in ["R", "L", "W", "S"]:
        term = 0.5 * (to_num(d[prof_cols[skill]]) / 7.0) + 0.5 * (H[skill] / K)
        score += WEIGHTS[skill] * term
    return score

# aggregateScore.py corrections retained for relaxed output
AOA_FIX_IDS = {2, 3, 5, 6, 7, 8, 9, 14, 15, 20, 22, 24, 28, 34}
AOA_SLOTS = {
    1: IMMERSION_L1,
    2: IMMERSION_L2,
    3: IMMERSION_L3,
}
PROF_SLOTS = {
    1: PROF_L1,
    2: PROF_L2,
    3: PROF_L3,
}
HOURS_SLOTS = {
    1: HOURS_L1,
    2: HOURS_L2,
    3: HOURS_L3,
}

df_corr = df.copy()
age_num = to_num(df_corr[AGE_COL])
openneuro_num = to_num(df_corr[OPENNEURO_COL])

aoa_cols = []
for imm in AOA_SLOTS.values():
    aoa_cols.extend([imm["aoa_R"], imm["aoa_L"], imm["aoa_W"], imm["aoa_S"]])

for col in aoa_cols:
    orig = to_num(df_corr[col])
    mask_manual = openneuro_num.isin(AOA_FIX_IDS)
    mask_auto = orig > age_num
    df_corr[col] = orig.where(~(mask_manual | mask_auto), age_num - orig).astype(str)

for you_col, hardcode_id20 in [(YOU_L1_COL, 27), (YOU_L2_COL, 15), (YOU_L3_COL, np.nan)]:
    orig = to_num(df_corr[you_col])
    result_you = orig.copy()
    result_you = result_you.where(openneuro_num != 34, age_num - orig)
    if not pd.isna(hardcode_id20):
        result_you = result_you.where(openneuro_num != 20, hardcode_id20)
    df_corr[you_col] = result_you.astype(str)

for imm in AOA_SLOTS.values():
    cols = [imm["aoa_R"], imm["aoa_L"], imm["aoa_W"], imm["aoa_S"]]
    numeric_block = df_corr[cols].apply(to_num)
    row_min = numeric_block.min(axis=1)
    for col in cols:
        col_vals = to_num(df_corr[col])
        df_corr[col] = col_vals.where(col_vals.notna(), row_min).astype(str)

# compute raw slot scores
prof_s1 = compute_proficiency(df, PROF_L1)
prof_s2 = compute_proficiency(df, PROF_L2)
imm_s1  = compute_immersion(df, IMMERSION_L1, AGE_COL)
imm_s2  = compute_immersion(df, IMMERSION_L2, AGE_COL)
dom_s1  = compute_dominance(df, PROF_L1, HOURS_L1)
dom_s2  = compute_dominance(df, PROF_L2, HOURS_L2)

result = df[[
    ID_COL, OPENNEURO_COL, AGE_COL,
    L1_NAME_COL, L2_NAME_COL, L3_NAME_COL,
    LANG_LABEL_COL, LANG_LABEL_COL_L2, LANG_LABEL_COL_L3,
    *list(PROF_L1.values()), *list(PROF_L2.values()), *list(PROF_L3.values()),
    *list(IMMERSION_L1.values()), *list(IMMERSION_L2.values()), *list(IMMERSION_L3.values()),
    HOURS_LANG_LABEL_L1, HOURS_LANG_LABEL_L2, HOURS_LANG_LABEL_L3,
    TALK_LANG_LABEL_L1, TALK_LANG_LABEL_L2, TALK_LANG_LABEL_L3,
    *list(HOURS_L1.values()), *list(HOURS_L2.values()), *list(HOURS_L3.values()),
]].copy()

result["Proficiency_L1"] = prof_s1
result["Proficiency_L2"] = prof_s2
result["Immersion_L1"] = imm_s1
result["Immersion_L2"] = imm_s2
result["Dominance_L1"] = dom_s1
result["Dominance_L2"] = dom_s2
result["Dominance_EN_ratio"] = dom_s2 / dom_s1

score_cols = [c for c in result.columns if c.startswith(("Proficiency","Immersion","Dominance"))]
result[score_cols] = result[score_cols].apply(pd.to_numeric, errors="coerce").round(4)

try:
    result.to_csv(OUTPUT_FILE, sep="\t", index=False)
    print(f"Saved {len(result)} rows -> {OUTPUT_FILE}")
except PermissionError:
    alt_out = OUTPUT_FILE.replace(".tsv", "_new.tsv")
    result.to_csv(alt_out, sep="\t", index=False)
    print(f"Saved {len(result)} rows -> {alt_out} (original locked)")


# ---- relaxed simulation with dynamic label mapping + corrections ----
slot5_en = lang_slot_multi([df_corr[L1_NAME_COL], df_corr[L2_NAME_COL], df_corr[L3_NAME_COL]], "english")
slot5_ch = lang_slot_multi([df_corr[L1_NAME_COL], df_corr[L2_NAME_COL], df_corr[L3_NAME_COL]], "chinese")
slot11_en = lang_slot_multi([df_corr[LANG_LABEL_COL], df_corr[LANG_LABEL_COL_L2], df_corr[LANG_LABEL_COL_L3]], "english")
slot11_ch = lang_slot_multi([df_corr[LANG_LABEL_COL], df_corr[LANG_LABEL_COL_L2], df_corr[LANG_LABEL_COL_L3]], "chinese")
slot14_en = lang_slot_multi([df_corr[HOURS_LANG_LABEL_L1], df_corr[HOURS_LANG_LABEL_L2], df_corr[HOURS_LANG_LABEL_L3]], "english")
slot14_ch = lang_slot_multi([df_corr[HOURS_LANG_LABEL_L1], df_corr[HOURS_LANG_LABEL_L2], df_corr[HOURS_LANG_LABEL_L3]], "chinese")

prof_l2_relaxed = pd.Series(0.0, index=df_corr.index)
prof_l1_relaxed = pd.Series(0.0, index=df_corr.index)
imm_l2_relaxed = pd.Series(0.0, index=df_corr.index)
imm_l1_relaxed = pd.Series(0.0, index=df_corr.index)
dom_l2_relaxed = pd.Series(0.0, index=df_corr.index)
dom_l1_relaxed = pd.Series(0.0, index=df_corr.index)

age = to_num(df_corr[AGE_COL])
you_l2 = pick_by_slot(slot5_en, df_corr, [YOU_L1_COL, YOU_L2_COL, YOU_L3_COL])
you_l1 = pick_by_slot(slot5_ch, df_corr, [YOU_L1_COL, YOU_L2_COL, YOU_L3_COL])

for skill, aoa_key in [("R", "aoa_R"), ("L", "aoa_L"), ("W", "aoa_W"), ("S", "aoa_S")]:
    prof_l2 = pick_by_slot(slot11_en, df_corr, [PROF_L1[skill], PROF_L2[skill], PROF_L3[skill]])
    prof_l1 = pick_by_slot(slot11_ch, df_corr, [PROF_L1[skill], PROF_L2[skill], PROF_L3[skill]])
    prof_l2_relaxed += WEIGHTS[skill] * (prof_l2 / 7.0)
    prof_l1_relaxed += WEIGHTS[skill] * (prof_l1 / 7.0)

    aoa_l2 = pick_by_slot(slot5_en, df_corr, [IMMERSION_L1[aoa_key], IMMERSION_L2[aoa_key], IMMERSION_L3[aoa_key]])
    aoa_l1 = pick_by_slot(slot5_ch, df_corr, [IMMERSION_L1[aoa_key], IMMERSION_L2[aoa_key], IMMERSION_L3[aoa_key]])
    imm_l2_relaxed += WEIGHTS[skill] * (0.5 * (1 - aoa_l2 / age) + 0.5 * (you_l2 / age))
    imm_l1_relaxed += WEIGHTS[skill] * (0.5 * (1 - aoa_l1 / age) + 0.5 * (you_l1 / age))

    if skill == "R":
        aoa_l2_r, aoa_l1_r = aoa_l2, aoa_l1
    elif skill == "L":
        aoa_l2_l, aoa_l1_l = aoa_l2, aoa_l1
    elif skill == "W":
        aoa_l2_w, aoa_l1_w = aoa_l2, aoa_l1
    else:
        aoa_l2_s, aoa_l1_s = aoa_l2, aoa_l1

hour_sets = {
    "L": ["tv", "radio"],
    "R": ["read_fun", "read_work"],
    "W": ["write_fr", "write_wk"],
    "S": ["fam", "friends", "class", "cowork"],
}
for skill, hour_keys in hour_sets.items():
    hours_l2 = pd.Series(0.0, index=df_corr.index)
    hours_l1 = pd.Series(0.0, index=df_corr.index)
    for key in hour_keys:
        cols = [HOURS_L1[key], HOURS_L2[key], HOURS_L3[key]]
        hours_l2 = hours_l2 + pick_by_slot(slot14_en, df_corr, cols).fillna(0)
        hours_l1 = hours_l1 + pick_by_slot(slot14_ch, df_corr, cols).fillna(0)
    prof_l2 = pick_by_slot(slot11_en, df_corr, [PROF_L1[skill], PROF_L2[skill], PROF_L3[skill]])
    prof_l1 = pick_by_slot(slot11_ch, df_corr, [PROF_L1[skill], PROF_L2[skill], PROF_L3[skill]])
    dom_l2_relaxed += WEIGHTS[skill] * (0.5 * (prof_l2 / 7.0) + 0.5 * (hours_l2 / K))
    dom_l1_relaxed += WEIGHTS[skill] * (0.5 * (prof_l1 / 7.0) + 0.5 * (hours_l1 / K))

prof_l2_relaxed = prof_l2_relaxed.where(slot11_en != 0, np.nan)
prof_l1_relaxed = prof_l1_relaxed.where(slot11_ch != 0, np.nan)
imm_l2_relaxed = imm_l2_relaxed.where(slot5_en != 0, np.nan).clip(lower=0)
imm_l1_relaxed = imm_l1_relaxed.where(slot5_ch != 0, np.nan).clip(lower=0)
dom_l2_relaxed = dom_l2_relaxed.where((slot11_en != 0) & (slot14_en != 0), np.nan)
dom_l1_relaxed = dom_l1_relaxed.where((slot11_ch != 0) & (slot14_ch != 0), np.nan)

relaxed = result.copy()
relaxed["Proficiency_L1_relaxed"] = prof_l1_relaxed
relaxed["Proficiency_L2_relaxed"] = prof_l2_relaxed
relaxed["Immersion_L1_relaxed"] = imm_l1_relaxed
relaxed["Immersion_L2_relaxed"] = imm_l2_relaxed
relaxed["YoU_L1_relaxed"] = you_l1
relaxed["YoU_L2_relaxed"] = you_l2
relaxed["AoA_L1_R_relaxed"] = aoa_l1_r
relaxed["AoA_L1_L_relaxed"] = aoa_l1_l
relaxed["AoA_L1_W_relaxed"] = aoa_l1_w
relaxed["AoA_L1_S_relaxed"] = aoa_l1_s
relaxed["AoA_L2_R_relaxed"] = aoa_l2_r
relaxed["AoA_L2_L_relaxed"] = aoa_l2_l
relaxed["AoA_L2_W_relaxed"] = aoa_l2_w
relaxed["AoA_L2_S_relaxed"] = aoa_l2_s
relaxed["Dominance_L1_relaxed"] = dom_l1_relaxed
relaxed["Dominance_L2_relaxed"] = dom_l2_relaxed
relaxed["Dominance_EN_ratio_relaxed"] = dom_l2_relaxed / dom_l1_relaxed

try:
    relaxed.to_csv(OUTPUT_FILE_RELAXED, sep="\t", index=False)
    print(f"Saved relaxed simulation -> {OUTPUT_FILE_RELAXED}")
except PermissionError:
    alt_relaxed = OUTPUT_FILE_RELAXED.replace(".tsv", "_new.tsv")
    relaxed.to_csv(alt_relaxed, sep="\t", index=False)
    print(f"Saved relaxed simulation -> {alt_relaxed} (original locked)")
print(f"Relaxed L2_Dominance missing: {pd.to_numeric(relaxed['Dominance_L2_relaxed'], errors='coerce').isna().sum()}")
