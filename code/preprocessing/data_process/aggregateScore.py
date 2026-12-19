"""
LHQ Aggregate Scores Calculator
Computes Language Proficiency, Immersion, and Dominance for Chinese (L1) and English (L2)

Key rules
- 5.x (AoA/YoU): use the language label in 5.1/5.2 to decide Chinese vs English
- 11.x (proficiency): use the language label in 11.1/11.2 to decide Chinese vs English
- 14.x and 15.x (hours): use their language labels; only accept hours if 14.x and 15.x agree
- If a target language is not present in a section, the related score is left missing

Corrections applied
1. AoA age-years fix: OpenNeuroID 34,2,5,6,7,8,20,28
2. YoU manual fix: OpenNeuroID 34 -> Age - YoU_raw; OpenNeuroID 20 -> hardcoded (L1=27, L2=15)
3. AoA intra-skill imputation within each slot
"""

import os
import pandas as pd
import numpy as np

# ---- 1. Load data ----
INPUT_FILE  = r"correct_analysis\\data\\L2_Adults_LHQComplete.csv"   # <-- change to your actual file path
OUTPUT_FILE = r"correct_analysis\\results\\aggregate\\lhq_aggregate_scores.tsv"
OUTPUT_XLSX = r"correct_analysis\\results\\aggregate\\lhq_aggregate_scores.xlsx"

# Auto-detect delimiter by extension
_sep = "\t" if str(INPUT_FILE).lower().endswith(".tsv") else ","
df = pd.read_csv(INPUT_FILE, sep=_sep, dtype=str)

# Ensure output directory exists
_out_dir = os.path.dirname(OUTPUT_FILE)
if _out_dir:
    os.makedirs(_out_dir, exist_ok=True)

AGE_COL             = "1. Age"
ID_COL              = "Participant ID"
OPENNEURO_COL       = "OpenNeuroID"
L1_NAME_COL         = "5.1 Native lanaguage: Language 1"
L2_NAME_COL         = "5.2 Language 2"
LANG_LABEL_COL      = "11.1 [Rating for current ability] Language 1"
LANG_LABEL_COL_L2   = "11.2 [Rating for current ability] Language 2"
HOURS_LANG_LABEL_L1 = "14.1 [Hours per day spent on the different activities] Language 1"
HOURS_LANG_LABEL_L2 = "14.2 [Hours per day spent on the different activities] Language 2"
TALK_LANG_LABEL_L1  = "15.1 [Hours per day spent on talking with different group of people] Language 1"
TALK_LANG_LABEL_L2  = "15.2 [Hours per day spent on talking with different group of people] Language 2"
YOU_L1_COL          = "5.1 Years of using language 1"
YOU_L2_COL          = "5.2 Years of using language 2"

# ---- 2. Helpers ----
def to_num(series):
    return pd.to_numeric(series, errors="coerce")

def normalize_lang(val):
    s = str(val).strip().lower()
    if s == "nan" or s == "":
        return None
    if "chinese" in s or "mandarin" in s:
        return "chinese"
    if "english" in s:
        return "english"
    return None

def lang_slot(series1, series2, target):
    s1 = series1.apply(normalize_lang)
    s2 = series2.apply(normalize_lang)
    return np.where(s1 == target, 1, np.where(s2 == target, 2, 0))

def pick_score(slot, score1, score2):
    return np.where(slot == 1, score1, np.where(slot == 2, score2, np.nan))

def pick_cols(slot, cols1, cols2):
    if slot == 1:
        return cols1
    if slot == 2:
        return cols2
    return []

def combine_dominance(prof_slot, hours_slot, dom11, dom12, dom21, dom22):
    return np.where(
        (prof_slot == 1) & (hours_slot == 1), dom11,
        np.where(
            (prof_slot == 1) & (hours_slot == 2), dom12,
            np.where(
                (prof_slot == 2) & (hours_slot == 1), dom21,
                np.where(
                    (prof_slot == 2) & (hours_slot == 2), dom22, np.nan
                )
            )
        )
    )

# ---- 3. AoA and YoU corrections ----
# AoA auto-fix rule: if AoA > Age, treat AoA as "years of use" and convert to Age - AoA.
AOA_FIX_IDS = {2, 3, 5, 6, 7, 8, 9, 14, 15, 20, 22, 24, 28, 34}  # manual list (still applied)

AOA_COLS = [
    "5.1 Age of starting using language 1 in listening",
    "5.1 Age of starting using language 1 in speaking",
    "5.1 Age of starting using language 1 in reading",
    "5.1 Age of starting using language 1 in writing",
    "5.2 Age of starting using language 2 in listening",
    "5.2 Age of starting using language 2 in speaking",
    "5.2 Age of starting using language 2 in reading",
    "5.2 Age of starting using language 2 in writing",
]

df_corr = df.copy()
age_num       = to_num(df_corr[AGE_COL])
openneuro_num = to_num(df_corr[OPENNEURO_COL])

# AoA fix: corrected = Age - raw
for col in AOA_COLS:
    orig = to_num(df_corr[col])
    mask_manual = openneuro_num.isin(AOA_FIX_IDS)
    mask_auto = (orig > age_num)
    mask = mask_manual | mask_auto
    df_corr[col] = orig.where(~mask, age_num - orig).astype(str)

# YoU fix
for you_col, hardcode_id20 in [(YOU_L1_COL, 27), (YOU_L2_COL, 15)]:
    orig = to_num(df_corr[you_col])
    result_you = orig.copy()
    result_you = result_you.where(openneuro_num != 34, age_num - orig)   # id34: Age - raw
    result_you = result_you.where(openneuro_num != 20, hardcode_id20)    # id20: hardcoded
    df_corr[you_col] = result_you.astype(str)

# ---- 4. AoA intra-skill imputation ----
AOA_SLOTS = {
    "L1": [
        "5.1 Age of starting using language 1 in reading",
        "5.1 Age of starting using language 1 in listening",
        "5.1 Age of starting using language 1 in writing",
        "5.1 Age of starting using language 1 in speaking",
    ],
    "L2": [
        "5.2 Age of starting using language 2 in reading",
        "5.2 Age of starting using language 2 in listening",
        "5.2 Age of starting using language 2 in writing",
        "5.2 Age of starting using language 2 in speaking",
    ],
}

for _, cols in AOA_SLOTS.items():
    numeric_block = df_corr[cols].apply(to_num)
    row_min = numeric_block.min(axis=1)  # NaN only if all four are NaN
    for col in cols:
        col_vals = to_num(df_corr[col])
        df_corr[col] = col_vals.where(col_vals.notna(), row_min).astype(str)

# ---- 5. Column mappings ----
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

WEIGHTS = {"R": 0.25, "L": 0.25, "W": 0.25, "S": 0.25}
K = 16.0

# ---- 6. Score functions ----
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

# ---- 7. Fix 15.x swap if 14.x vs 15.x are reversed (Chinese/English only) ----
lang14_1 = df_corr[HOURS_LANG_LABEL_L1].apply(normalize_lang)
lang14_2 = df_corr[HOURS_LANG_LABEL_L2].apply(normalize_lang)
lang15_1 = df_corr[TALK_LANG_LABEL_L1].apply(normalize_lang)
lang15_2 = df_corr[TALK_LANG_LABEL_L2].apply(normalize_lang)

mask_valid_14 = lang14_1.isin(["chinese", "english"]) & lang14_2.isin(["chinese", "english"])
mask_valid_15 = lang15_1.isin(["chinese", "english"]) & lang15_2.isin(["chinese", "english"])
mask_swapped = (
    mask_valid_14 & mask_valid_15 &
    (lang14_1 == lang15_2) & (lang14_2 == lang15_1) &
    (lang14_1 != lang14_2)
)
swap_15_count = int(mask_swapped.sum())

# Swap 15.x labels and values when reversed
if mask_swapped.any():
    df_corr.loc[mask_swapped, [TALK_LANG_LABEL_L1, TALK_LANG_LABEL_L2]] = (
        df_corr.loc[mask_swapped, [TALK_LANG_LABEL_L2, TALK_LANG_LABEL_L1]].values
    )
    swap_pairs_15 = [
        ("15.1 With family", "15.2 With family"),
        ("15.1 With friends", "15.2 With friends"),
        ("15.1 With classmates", "15.2 With classmates"),
        ("15.1 With coworkers", "15.2 With coworkers"),
    ]
    for c1, c2 in swap_pairs_15:
        df_corr.loc[mask_swapped, [c1, c2]] = df_corr.loc[mask_swapped, [c2, c1]].values

# ---- 8. Language-slot mapping (per section) ----
slot5_ch   = lang_slot(df_corr[L1_NAME_COL],         df_corr[L2_NAME_COL],          "chinese")
slot5_en   = lang_slot(df_corr[L1_NAME_COL],         df_corr[L2_NAME_COL],          "english")
slot11_ch  = lang_slot(df_corr[LANG_LABEL_COL],      df_corr[LANG_LABEL_COL_L2],   "chinese")
slot11_en  = lang_slot(df_corr[LANG_LABEL_COL],      df_corr[LANG_LABEL_COL_L2],   "english")
slot14_ch  = lang_slot(df_corr[HOURS_LANG_LABEL_L1], df_corr[HOURS_LANG_LABEL_L2], "chinese")
slot14_en  = lang_slot(df_corr[HOURS_LANG_LABEL_L1], df_corr[HOURS_LANG_LABEL_L2], "english")
slot15_ch  = lang_slot(df_corr[TALK_LANG_LABEL_L1],  df_corr[TALK_LANG_LABEL_L2],  "chinese")
slot15_en  = lang_slot(df_corr[TALK_LANG_LABEL_L1],  df_corr[TALK_LANG_LABEL_L2],  "english")

# Hours slot uses 14.x label only (do not block on 15.x mismatch)
hours_slot_ch = np.where(slot14_ch != 0, slot14_ch, 0)
hours_slot_en = np.where(slot14_en != 0, slot14_en, 0)
hours_mismatch_ch = (slot14_ch != 0) & (slot15_ch != 0) & (slot14_ch != slot15_ch)
hours_mismatch_en = (slot14_en != 0) & (slot15_en != 0) & (slot14_en != slot15_en)

# ---- 8. Compute scores for both slots (by section) ----
prof_s1 = compute_proficiency(df_corr, PROF_L1)
prof_s2 = compute_proficiency(df_corr, PROF_L2)
imm_s1  = compute_immersion(df_corr, IMMERSION_L1, AGE_COL)
imm_s2  = compute_immersion(df_corr, IMMERSION_L2, AGE_COL)
dom_11  = compute_dominance(df_corr, PROF_L1, HOURS_L1)
dom_22  = compute_dominance(df_corr, PROF_L2, HOURS_L2)
dom_12  = compute_dominance(df_corr, PROF_L1, HOURS_L2)
dom_21  = compute_dominance(df_corr, PROF_L2, HOURS_L1)

# ---- 9. Assign language-specific scores (L1=Chinese, L2=English) ----
# Proficiency uses 11.x language labels
# Immersion uses 5.x language labels
# Dominance uses 11.x (prof) + 14/15.x (hours), allowing cross-slot mix

df_corr["L1_Proficiency"] = pick_score(slot11_ch, prof_s1, prof_s2)
df_corr["L2_Proficiency"] = pick_score(slot11_en, prof_s1, prof_s2)

df_corr["L1_Immersion"] = pick_score(slot5_ch, imm_s1, imm_s2)
df_corr["L2_Immersion"] = pick_score(slot5_en, imm_s1, imm_s2)

df_corr["L1_Dominance"] = combine_dominance(slot11_ch, hours_slot_ch, dom_11, dom_12, dom_21, dom_22)
df_corr["L2_Dominance"] = combine_dominance(slot11_en, hours_slot_en, dom_11, dom_12, dom_21, dom_22)

df_corr["Dominance_EN_ratio"] = df_corr["L2_Dominance"] / df_corr["L1_Dominance"]
df_corr.loc[df_corr["L1_Dominance"].isna(), "Dominance_EN_ratio"] = np.nan
df_corr.loc[df_corr["L2_Dominance"].isna(), "Dominance_EN_ratio"] = np.nan

# ---- 10. currentBest aggregate (by 11.1 language) ----
best_lang = df_corr[LANG_LABEL_COL].apply(normalize_lang)

df_corr["currentBest_Proficiency"] = np.where(best_lang == "chinese", df_corr["L1_Proficiency"],
                                    np.where(best_lang == "english", df_corr["L2_Proficiency"], np.nan))
df_corr["currentBest_Immersion"] = np.where(best_lang == "chinese", df_corr["L1_Immersion"],
                                  np.where(best_lang == "english", df_corr["L2_Immersion"], np.nan))
df_corr["currentBest_Dominance"] = np.where(best_lang == "chinese", df_corr["L1_Dominance"],
                                  np.where(best_lang == "english", df_corr["L2_Dominance"], np.nan))
df_corr["currentBest_Dominance_EN_ratio"] = np.where(
    best_lang == "english", 1.0,
    np.where(best_lang == "chinese", 0.0, np.nan))

# ---- 11. NaN tracking -> qc_comment ----
# For each subject, note missing language labels or missing numeric inputs

slot11_ch_s = pd.Series(slot11_ch, index=df_corr.index)
slot11_en_s = pd.Series(slot11_en, index=df_corr.index)
slot5_ch_s  = pd.Series(slot5_ch,  index=df_corr.index)
slot5_en_s  = pd.Series(slot5_en,  index=df_corr.index)
hours_slot_ch_s = pd.Series(hours_slot_ch, index=df_corr.index)
hours_slot_en_s = pd.Series(hours_slot_en, index=df_corr.index)
hours_mismatch_ch_s = pd.Series(hours_mismatch_ch, index=df_corr.index)
hours_mismatch_en_s = pd.Series(hours_mismatch_en, index=df_corr.index)

SCORE_INPUT_MAP = {
    "L1_Proficiency": (slot11_ch_s, list(PROF_L1.values()), list(PROF_L2.values())),
    "L2_Proficiency": (slot11_en_s, list(PROF_L1.values()), list(PROF_L2.values())),
    "L1_Immersion":   (slot5_ch_s,  list(IMMERSION_L1.values()), list(IMMERSION_L2.values())),
    "L2_Immersion":   (slot5_en_s,  list(IMMERSION_L1.values()), list(IMMERSION_L2.values())),
}

comments = []
for idx, row in df_corr.iterrows():
    notes = []

    # Language-label availability checks
    if pd.isna(row.get("L1_Proficiency")) and slot11_ch_s.loc[idx] == 0:
        notes.append("L1_Proficiency: no Chinese in 11.x")
    if pd.isna(row.get("L2_Proficiency")) and slot11_en_s.loc[idx] == 0:
        notes.append("L2_Proficiency: no English in 11.x")

    if pd.isna(row.get("L1_Immersion")) and slot5_ch_s.loc[idx] == 0:
        notes.append("L1_Immersion: no Chinese in 5.x")
    if pd.isna(row.get("L2_Immersion")) and slot5_en_s.loc[idx] == 0:
        notes.append("L2_Immersion: no English in 5.x")

    # Dominance: requires prof-slot (11.x) and hours-slot (14.x)
    if pd.isna(row.get("L1_Dominance")):
        if slot11_ch_s.loc[idx] == 0:
            notes.append("L1_Dominance: no Chinese in 11.x")
        elif hours_slot_ch_s.loc[idx] == 0:
            notes.append("L1_Dominance: no Chinese in 14.x")

    if pd.isna(row.get("L2_Dominance")):
        if slot11_en_s.loc[idx] == 0:
            notes.append("L2_Dominance: no English in 11.x")
        elif hours_slot_en_s.loc[idx] == 0:
            notes.append("L2_Dominance: no English in 14.x")

    # Missing numeric inputs (when language slots exist)
    for score_col, (slot_series, cols1, cols2) in SCORE_INPUT_MAP.items():
        if not pd.isna(row.get(score_col, np.nan)):
            continue
        slot = int(slot_series.loc[idx])
        input_cols = pick_cols(slot, cols1, cols2)
        if input_cols:
            missing = [c for c in input_cols
                       if c in df_corr.columns
                       and pd.isna(pd.to_numeric(row.get(c, np.nan), errors="coerce"))]
            if missing:
                notes.append(f"{score_col}: missing [{', '.join(missing)}]")

    # Dominance missing numeric (if prof/hour slots are valid)
    if pd.isna(row.get("L1_Dominance")) and slot11_ch_s.loc[idx] in (1, 2) and hours_slot_ch_s.loc[idx] in (1, 2):
        prof_cols = pick_cols(int(slot11_ch_s.loc[idx]), list(PROF_L1.values()), list(PROF_L2.values()))
        hour_cols = pick_cols(int(hours_slot_ch_s.loc[idx]), list(HOURS_L1.values()), list(HOURS_L2.values()))
        input_cols = prof_cols + hour_cols
        missing = [c for c in input_cols
                   if c in df_corr.columns
                   and pd.isna(pd.to_numeric(row.get(c, np.nan), errors="coerce"))]
        if missing:
            notes.append(f"L1_Dominance: missing [{', '.join(missing)}]")

    if pd.isna(row.get("L2_Dominance")) and slot11_en_s.loc[idx] in (1, 2) and hours_slot_en_s.loc[idx] in (1, 2):
        prof_cols = pick_cols(int(slot11_en_s.loc[idx]), list(PROF_L1.values()), list(PROF_L2.values()))
        hour_cols = pick_cols(int(hours_slot_en_s.loc[idx]), list(HOURS_L1.values()), list(HOURS_L2.values()))
        input_cols = prof_cols + hour_cols
        missing = [c for c in input_cols
                   if c in df_corr.columns
                   and pd.isna(pd.to_numeric(row.get(c, np.nan), errors="coerce"))]
        if missing:
            notes.append(f"L2_Dominance: missing [{', '.join(missing)}]")

    # currentBest language
    if pd.isna(row.get("currentBest_Proficiency")) or pd.isna(row.get("currentBest_Immersion")) or pd.isna(row.get("currentBest_Dominance")):
        lang = normalize_lang(row.get(LANG_LABEL_COL))
        if lang is None:
            notes.append("currentBest: 11.1 not Chinese/English")

    comments.append("; ".join(notes) if notes else "")

df_corr["qc_comment"] = comments

# ---- 12. Build corrected/uncorrected non-aggregate sheets ----
# Sheet2: uncorrected (copy from source)
sheet2_uncorrect_cols = [
    ID_COL, OPENNEURO_COL, AGE_COL,
    L1_NAME_COL, L2_NAME_COL,
    LANG_LABEL_COL, LANG_LABEL_COL_L2,
    *list(PROF_L1.values()), *list(PROF_L2.values()),
    *list(IMMERSION_L1.values()), *list(IMMERSION_L2.values()),
    HOURS_LANG_LABEL_L1, HOURS_LANG_LABEL_L2,
    TALK_LANG_LABEL_L1, TALK_LANG_LABEL_L2,
    *list(HOURS_L1.values()), *list(HOURS_L2.values()),
]
sheet2_uncorrect_cols = [c for c in sheet2_uncorrect_cols if c in df.columns]
sheet2_uncorrect = df[sheet2_uncorrect_cols].copy()

# Sheet1: corrected (L1=Chinese, L2=English)
sheet1 = pd.DataFrame()
sheet1[[ID_COL, OPENNEURO_COL, AGE_COL]] = df_corr[[ID_COL, OPENNEURO_COL, AGE_COL]]

# 5.x labels
sheet1[L1_NAME_COL] = np.where(slot5_ch != 0, "Chinese", np.nan)
sheet1[L2_NAME_COL] = np.where(slot5_en != 0, "English", np.nan)

# 5.x AoA + YoU
for c1, c2 in zip(list(IMMERSION_L1.values()), list(IMMERSION_L2.values())):
    sheet1[c1] = pick_score(slot5_ch, df_corr[c1], df_corr[c2])
    sheet1[c2] = pick_score(slot5_en, df_corr[c1], df_corr[c2])

# 11.x labels + skills
sheet1[LANG_LABEL_COL] = np.where(slot11_ch != 0, "Chinese", np.nan)
sheet1[LANG_LABEL_COL_L2] = np.where(slot11_en != 0, "English", np.nan)
for c1, c2 in zip(list(PROF_L1.values()), list(PROF_L2.values())):
    sheet1[c1] = pick_score(slot11_ch, df_corr[c1], df_corr[c2])
    sheet1[c2] = pick_score(slot11_en, df_corr[c1], df_corr[c2])

# 14.x labels + activity hours
sheet1[HOURS_LANG_LABEL_L1] = np.where(slot14_ch != 0, "Chinese", np.nan)
sheet1[HOURS_LANG_LABEL_L2] = np.where(slot14_en != 0, "English", np.nan)
cols_14_1 = [v for v in HOURS_L1.values() if v.startswith("14.")]
cols_14_2 = [v for v in HOURS_L2.values() if v.startswith("14.")]
for c1, c2 in zip(cols_14_1, cols_14_2):
    sheet1[c1] = pick_score(slot14_ch, df_corr[c1], df_corr[c2])
    sheet1[c2] = pick_score(slot14_en, df_corr[c1], df_corr[c2])

# 15.x labels + talking hours
sheet1[TALK_LANG_LABEL_L1] = np.where(slot15_ch != 0, "Chinese", np.nan)
sheet1[TALK_LANG_LABEL_L2] = np.where(slot15_en != 0, "English", np.nan)
cols_15_1 = [v for v in HOURS_L1.values() if v.startswith("15.")]
cols_15_2 = [v for v in HOURS_L2.values() if v.startswith("15.")]
for c1, c2 in zip(cols_15_1, cols_15_2):
    sheet1[c1] = pick_score(slot15_ch, df_corr[c1], df_corr[c2])
    sheet1[c2] = pick_score(slot15_en, df_corr[c1], df_corr[c2])

 
# Aggregate scores in sheet1
sheet1["L1_Proficiency"] = df_corr["L1_Proficiency"]
sheet1["L1_Immersion"] = df_corr["L1_Immersion"]
sheet1["L1_Dominance"] = df_corr["L1_Dominance"]
sheet1["L2_Proficiency"] = df_corr["L2_Proficiency"]
sheet1["L2_Immersion"] = df_corr["L2_Immersion"]
sheet1["L2_Dominance"] = df_corr["L2_Dominance"]
sheet1["Dominance_EN_ratio"] = df_corr["Dominance_EN_ratio"]
sheet1["currentBest_Proficiency"] = df_corr["currentBest_Proficiency"]
sheet1["currentBest_Immersion"] = df_corr["currentBest_Immersion"]
sheet1["currentBest_Dominance"] = df_corr["currentBest_Dominance"]
sheet1["currentBest_Dominance_EN_ratio"] = df_corr["currentBest_Dominance_EN_ratio"]

# ---- 13. Select and save output ----
out_cols = [
    # Subject info
    ID_COL, OPENNEURO_COL, AGE_COL,
    L1_NAME_COL, L2_NAME_COL,

    # Proficiency input: Q11
    LANG_LABEL_COL,
    *list(PROF_L1.values()),
    LANG_LABEL_COL_L2,
    *list(PROF_L2.values()),

    # Immersion input: Q5 AoA + YoU
    *list(IMMERSION_L1.values()),
    *list(IMMERSION_L2.values()),

    # Dominance input: Q14 hours + Q15 speaking
    HOURS_LANG_LABEL_L1,
    *list(HOURS_L1.values()),
    HOURS_LANG_LABEL_L2,
    *list(HOURS_L2.values()),
    TALK_LANG_LABEL_L1,
    TALK_LANG_LABEL_L2,

    # Computed scores (language-specific)
    "L1_Proficiency", "L1_Immersion", "L1_Dominance",
    "L2_Proficiency", "L2_Immersion", "L2_Dominance",
    "Dominance_EN_ratio",

    # currentBest scores
    "currentBest_Proficiency", "currentBest_Immersion", "currentBest_Dominance",
    "currentBest_Dominance_EN_ratio",

    # QC
    "qc_comment",
]

out_cols = [c for c in out_cols if c in df_corr.columns]
result = df_corr[out_cols].copy()

score_cols = [c for c in result.columns
              if c.startswith(("L1_", "L2_", "currentBest_"))
              or c in ["Dominance_EN_ratio", "currentBest_Dominance_EN_ratio"]]
result[score_cols] = result[score_cols].apply(pd.to_numeric, errors="coerce").round(4)

try:
    result.to_csv(OUTPUT_FILE, sep="\t", index=False)
    print(f"Saved {len(result)} rows -> {OUTPUT_FILE}")
except PermissionError:
    alt_output = OUTPUT_FILE.replace(".tsv", "_new.tsv")
    result.to_csv(alt_output, sep="\t", index=False)
    print(f"Saved {len(result)} rows -> {alt_output} (original locked)")

# Write Excel with corrected + uncorrected sheets
try:
    with pd.ExcelWriter(OUTPUT_XLSX, engine="openpyxl") as writer:
        sheet1.to_excel(writer, sheet_name="sheet1_correct", index=False)
        sheet2_uncorrect.to_excel(writer, sheet_name="sheet2_uncorrect", index=False)
    print(f"Saved Excel -> {OUTPUT_XLSX}")
except Exception as e:
    alt_xlsx = OUTPUT_XLSX.replace(".xlsx", "_new.xlsx")
    with pd.ExcelWriter(alt_xlsx, engine="openpyxl") as writer:
        sheet1.to_excel(writer, sheet_name="sheet1_correct", index=False)
        sheet2_uncorrect.to_excel(writer, sheet_name="sheet2_uncorrect", index=False)
    print(f"Excel write failed on original ({e}); saved -> {alt_xlsx}")

# ---- 14. QC summary ----
print("\n-- Label coverage --")
print(f"Chinese in 5.x:  {(slot5_ch != 0).sum()}")
print(f"English in 5.x:  {(slot5_en != 0).sum()}")
print(f"Chinese in 11.x: {(slot11_ch != 0).sum()}")
print(f"English in 11.x: {(slot11_en != 0).sum()}")
print(f"Chinese in 14/15.x: {(hours_slot_ch != 0).sum()} (mismatch {hours_mismatch_ch.sum()})")
print(f"English in 14/15.x: {(hours_slot_en != 0).sum()} (mismatch {hours_mismatch_en.sum()})")
print(f"15.x swapped to match 14.x (Chinese/English only): {swap_15_count}")

has_comment = result["qc_comment"].str.len() > 0
print(f"\n-- Subjects with QC issues: {has_comment.sum()} --")
if has_comment.sum():
    print(result[has_comment][[ID_COL, OPENNEURO_COL, "qc_comment"]].to_string())
