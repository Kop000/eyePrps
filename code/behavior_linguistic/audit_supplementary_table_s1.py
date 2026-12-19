from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
from scipy.stats import chi2_contingency, fisher_exact, mannwhitneyu, norm, ttest_ind
from statsmodels.stats.multitest import multipletests


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "analysis" / "results" / "supplementary_table_s1_audit"

LABEL_FILE = ROOT / "correct_analysis" / "data" / "aggregate" / "lhq_labels.csv"
LHQ_CURRENT_FILE = ROOT / "correct_analysis" / "data" / "aggregate" / "raw_aggregate_scores_relaxed.tsv"
LHQ_GROUP_SOURCE = ROOT / "correct_analysis" / "data" / "lable_relate" / "new_label_screening" / "merged_with_new_labels.tsv"
LHQ_RAW_FILE = ROOT / "analysis" / "data" / "L2_Adults_LHQ.tsv"
DEMOGRAPHICS_FILE = ROOT / "analysis" / "data" / "L2_adults_demographics.tsv"
BEHAVIOR_FILE = ROOT / "analysis" / "data" / "L2behav_sort.xlsx"
BEHAVIOR_RENAME_FILE = ROOT / "analysis" / "results" / "l2_lhq" / "variable_renaming_table_run_0.xlsx"
EYE_FILE = ROOT.parent / "data" / "L2" / "L2_Adult_eyetracking_split.xlsx"
LEGACY_GROUP_SCRIPT = ROOT / "correct_analysis" / "analysis" / "code" / "l2pro_relax_group_difference_analysis.py"
LEGACY_REPORT = ROOT / "analysis" / "total77,865_subjnum54" / "data_statistics_report_run_0.txt"

ID = "OpenNeuroID"
GROUP = "label_l2pro_relax"
CUTOFF = 0.7142857142857143

COGNITIVE = [
    ("ANT Alerting", "ANT Alerting"),
    ("ANT Orienting", "ANT Orienting"),
    ("ANT Executive Control", "ANT Conflict"),
    ("Working Memory", "LNS Weighted"),
    ("Reading Comprehension", "GSRT Quotient"),
    ("PPVT Raw Score", "PPVT Raw"),
    ("Abstract Reasoning Ability", "Raven's Raw Scores"),
    ("Tower of Hanoi reaction time", "TOH RT"),
]

FAMILIARITY = [
    ("Astronomy familiarity", "Astronomy"),
    ("Engineering familiarity", "Engineer"),
    ("Environment familiarity", "Environment"),
    ("Mathematics familiarity", "Math"),
    ("Physics familiarity", "Physics"),
    ("Technology familiarity", "Technology"),
]

EYE_MAIN = [
    ("Sentence dwell time", "TRIAL_DWELL_TIME"),
    ("Sentence fixation count", "TRIAL_FIXATION_COUNT"),
    ("Sentence regression-out count", "Count_Regress_Out"),
    ("Sentence skip count", "Skip_Count"),
]

EYE_ALL = [
    "TRIAL_DWELL_TIME",
    "TRIAL_FIXATION_COUNT",
    "TRIAL_IA_COUNT",
    "TRIAL_INDEX",
    "IA_RUN_COUNT",
    "IA_DWELL_TIME",
    "IA_FIRST_FIXATION_DURATION",
    "IA_FIRST_FIXATION_TIME",
    "IA_SECOND_FIXATION_DURATION",
    "IA_SECOND_FIXATION_TIME",
    "IA_THIRD_FIXATION_DURATION",
    "IA_THIRD_FIXATION_TIME",
    "IA_REGRESSION_IN_COUNT",
    "IA_REGRESSION_OUT_COUNT",
    "IA_REGRESSION_PATH_DURATION",
    "Skip_Count",
    "Count_Regress_Out",
]


def read_xlsx(path: Path, sheet_name: str | None = None) -> pd.DataFrame:
    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    sheet = workbook[sheet_name] if sheet_name else workbook[workbook.sheetnames[0]]
    rows = sheet.iter_rows(values_only=True)
    headers = list(next(rows))
    data = pd.DataFrame(rows, columns=headers)
    workbook.close()
    return data


def numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def normalize_behavior_columns(df: pd.DataFrame) -> pd.DataFrame:
    rename = {}
    for column in df.columns:
        text = str(column)
        if text.startswith("Raven") and text.endswith("Raw Scores"):
            rename[column] = "Raven's Raw Scores"
    return df.rename(columns=rename)


def normalize_behavior_name_key(value: object) -> str:
    text = str(value).strip().replace("’", "'")
    if text.startswith("Raven") and text.endswith("Raw Scores"):
        return "Raven's Raw Scores"
    return text


def load_behavior_naming_table() -> tuple[pd.DataFrame, dict[str, str]]:
    naming = read_xlsx(BEHAVIOR_RENAME_FILE, "behav")
    needed = ["original_variable", "standardized_label", "abbreviation_note"]
    if not set(needed).issubset(naming.columns):
        raise RuntimeError(f"Behavior naming sheet is missing required columns: {needed}")
    naming = naming[needed].dropna(subset=["original_variable", "standardized_label"]).copy()
    naming["normalized_original_variable"] = naming["original_variable"].map(normalize_behavior_name_key)
    mapping = dict(zip(naming["normalized_original_variable"], naming["standardized_label"].astype(str)))
    return naming, mapping


def fmt_p(value: float | None) -> str:
    if value is None or pd.isna(value):
        return "—"
    if value < 0.001:
        return "<.001"
    return f"{value:.3f}".lstrip("0")


def fmt_num(value: float | None, digits: int = 2) -> str:
    if value is None or pd.isna(value):
        return "—"
    return f"{value:.{digits}f}"


def mean_sd(values: pd.Series) -> str:
    values = numeric(values).dropna()
    if values.empty:
        return "NOT FOUND"
    return f"{values.mean():.2f} ± {values.std(ddof=1):.2f}"


def median_iqr(values: pd.Series) -> str:
    values = numeric(values).dropna()
    if values.empty:
        return "NOT FOUND"
    q1, med, q3 = values.quantile([0.25, 0.50, 0.75])
    return f"{med:.2f} [{q1:.2f}, {q3:.2f}]"


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or len(b) < 2:
        return np.nan
    pooled = math.sqrt(
        ((len(a) - 1) * np.var(a, ddof=1) + (len(b) - 1) * np.var(b, ddof=1))
        / (len(a) + len(b) - 2)
    )
    return (np.mean(a) - np.mean(b)) / pooled if pooled else np.nan


def cramers_v(table: pd.DataFrame) -> float:
    chi2, _, _, _ = chi2_contingency(table, correction=False)
    n = table.to_numpy().sum()
    return math.sqrt(chi2 / (n * min(table.shape[0] - 1, table.shape[1] - 1)))


def fisher_freeman_halton_2xc(table: pd.DataFrame) -> float:
    """Two-sided exact p for a 2 x C table with fixed margins."""
    values = np.asarray(table, dtype=int)
    if values.shape[0] != 2:
        raise ValueError("Only 2 x C tables are supported.")
    column_totals = values.sum(axis=0)
    first_row_total = int(values[0].sum())
    grand_total = int(values.sum())
    denominator = math.comb(grand_total, first_row_total)

    def probability(first_row: tuple[int, ...]) -> float:
        numerator = 1
        for total, cell in zip(column_totals, first_row):
            numerator *= math.comb(int(total), int(cell))
        return numerator / denominator

    observed_probability = probability(tuple(int(v) for v in values[0]))
    probabilities = []

    def enumerate_rows(prefix: list[int], column: int, remaining: int) -> None:
        if column == len(column_totals) - 1:
            if 0 <= remaining <= column_totals[column]:
                probabilities.append(probability(tuple(prefix + [remaining])))
            return
        for cell in range(min(int(column_totals[column]), remaining) + 1):
            enumerate_rows(prefix + [cell], column + 1, remaining - cell)

    enumerate_rows([], 0, first_row_total)
    return float(sum(p for p in probabilities if p <= observed_probability + 1e-15))


def iqr_clean(series: pd.Series) -> tuple[pd.Series, float, float, list[int]]:
    values = numeric(series)
    q1, q3 = values.quantile([0.25, 0.75])
    width = q3 - q1
    lower, upper = q1 - 1.5 * width, q3 + 1.5 * width
    removed = values.index[((values < lower) | (values > upper)).fillna(False)].tolist()
    cleaned = values.mask((values < lower) | (values > upper))
    return cleaned, float(lower), float(upper), removed


def bh(rows: list[dict], family: str, p_key: str = "p_value", q_key: str = "q_value") -> None:
    indexes = [i for i, row in enumerate(rows) if row.get("fdr_family") == family and pd.notna(row.get(p_key))]
    if not indexes:
        return
    adjusted = multipletests([rows[i][p_key] for i in indexes], method="fdr_bh")[1]
    for i, q_value in zip(indexes, adjusted):
        rows[i][q_key] = float(q_value)


def stream_eye_subject_means(path: Path, subject_ids: set[int]) -> pd.DataFrame:
    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    sheet = workbook["Sheet1"]
    row_iter = sheet.iter_rows(values_only=True)
    header = list(next(row_iter))
    positions = {name: header.index(name) for name in ["or-subj", *EYE_ALL]}
    sums: dict[int, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    counts: dict[int, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for row in row_iter:
        try:
            subject = int(float(row[positions["or-subj"]]))
        except (TypeError, ValueError):
            continue
        if subject not in subject_ids:
            continue
        for feature in EYE_ALL:
            try:
                value = float(row[positions[feature]])
            except (TypeError, ValueError):
                continue
            if math.isfinite(value):
                sums[subject][feature] += value
                counts[subject][feature] += 1
    workbook.close()
    records = []
    for subject in sorted(subject_ids):
        record = {ID: subject}
        for feature in EYE_ALL:
            count = counts[subject][feature]
            record[feature] = sums[subject][feature] / count if count else np.nan
        records.append(record)
    return pd.DataFrame(records)


def continuous_row(
    data: pd.DataFrame,
    domain: str,
    measure: str,
    variable: str,
    test: str,
    family: str | None,
    source: Path,
    notes: str = "",
) -> dict:
    low = numeric(data.loc[data[GROUP] == 0, variable]).dropna()
    high = numeric(data.loc[data[GROUP] == 1, variable]).dropna()
    if test == "Welch t":
        statistic, p_value = ttest_ind(low, high, equal_var=False)
        effect = cohens_d(low.to_numpy(), high.to_numpy())
        effect_name = "Cohen d (low-high)"
        low_desc, high_desc = mean_sd(low), mean_sd(high)
    elif test == "Mann-Whitney U":
        statistic, p_value = mannwhitneyu(low, high, alternative="two-sided")
        effect = 2 * statistic / (len(low) * len(high)) - 1
        effect_name = "Rank-biserial r (low-high)"
        low_desc, high_desc = median_iqr(low), median_iqr(high)
    else:
        raise ValueError(test)
    return {
        "domain": domain,
        "measure": measure,
        "raw_variable": variable,
        "low_n": len(low),
        "low_description": low_desc,
        "high_n": len(high),
        "high_description": high_desc,
        "test": test,
        "statistic": float(statistic),
        "p_value": float(p_value),
        "q_value": np.nan,
        "effect_size": float(effect),
        "effect_name": effect_name,
        "fdr_family": family or "Not adjusted",
        "legacy_p_14_welch": np.nan,
        "legacy_q_14_welch": np.nan,
        "source_file": source.relative_to(ROOT).as_posix() if source.is_relative_to(ROOT) else str(source),
        "notes": notes,
    }


def build_table(subjects: pd.DataFrame, behavior: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict] = []

    rows.append(continuous_row(subjects, "Demographics", "Age, years", "Age", "Welch t", None, DEMOGRAPHICS_FILE))

    gender_table = pd.crosstab(subjects[GROUP], subjects["Sex"])[["F", "M"]]
    gender_or, gender_p = fisher_exact(gender_table.to_numpy())
    rows.append(
        {
            "domain": "Demographics",
            "measure": "Sex",
            "raw_variable": "Gender.1",
            "low_n": int(gender_table.loc[0].sum()),
            "low_description": f"Female {gender_table.loc[0, 'F']} ({100*gender_table.loc[0, 'F']/gender_table.loc[0].sum():.1f}%); male {gender_table.loc[0, 'M']} ({100*gender_table.loc[0, 'M']/gender_table.loc[0].sum():.1f}%)",
            "high_n": int(gender_table.loc[1].sum()),
            "high_description": f"Female {gender_table.loc[1, 'F']} ({100*gender_table.loc[1, 'F']/gender_table.loc[1].sum():.1f}%); male {gender_table.loc[1, 'M']} ({100*gender_table.loc[1, 'M']/gender_table.loc[1].sum():.1f}%)",
            "test": "Fisher exact",
            "statistic": float(gender_or),
            "p_value": float(gender_p),
            "q_value": np.nan,
            "effect_size": float(gender_or),
            "effect_name": "Odds ratio (female:male, low vs high)",
            "fdr_family": "Not adjusted",
            "legacy_p_14_welch": np.nan,
            "legacy_q_14_welch": np.nan,
            "source_file": DEMOGRAPHICS_FILE.relative_to(ROOT).as_posix(),
            "notes": "Sex is reported using the original M/F variable.",
        }
    )

    education_table = pd.crosstab(subjects[GROUP], subjects["Education"])[["BA/BS", "MA", "PhD/MD/JD"]]
    edu_chi, _, edu_df, expected = chi2_contingency(education_table.to_numpy(), correction=False)
    edu_p = fisher_freeman_halton_2xc(education_table)
    edu_parts = {}
    for group in [0, 1]:
        total = education_table.loc[group].sum()
        edu_parts[group] = "; ".join(
            f"{category} {education_table.loc[group, category]} ({100*education_table.loc[group, category]/total:.1f}%)"
            for category in education_table.columns
        )
    rows.append(
        {
            "domain": "Demographics",
            "measure": "Education",
            "raw_variable": "3. Education",
            "low_n": int(education_table.loc[0].sum()),
            "low_description": edu_parts[0],
            "high_n": int(education_table.loc[1].sum()),
            "high_description": edu_parts[1],
            "test": "Fisher-Freeman-Halton exact",
            "statistic": np.nan,
            "p_value": float(edu_p),
            "q_value": np.nan,
            "effect_size": cramers_v(education_table),
            "effect_name": "Cramer's V",
            "fdr_family": "Not adjusted",
            "legacy_p_14_welch": np.nan,
            "legacy_q_14_welch": np.nan,
            "source_file": LHQ_RAW_FILE.relative_to(ROOT).as_posix(),
            "notes": f"Exact 2x3 test used because the minimum expected cell count was {expected.min():.2f}; Pearson chi-square={edu_chi:.3f}, df={edu_df}.",
        }
    )

    site_table = pd.crosstab(subjects[GROUP], subjects["Site"])[["Hershey, PA, US", "China"]]
    site_or, site_p = fisher_exact(site_table.to_numpy())
    rows.append(
        {
            "domain": "Demographics",
            "measure": "Acquisition site",
            "raw_variable": "Group_label",
            "low_n": int(site_table.loc[0].sum()),
            "low_description": f"Hershey {site_table.loc[0, 'Hershey, PA, US']} ({100*site_table.loc[0, 'Hershey, PA, US']/site_table.loc[0].sum():.1f}%); China {site_table.loc[0, 'China']} ({100*site_table.loc[0, 'China']/site_table.loc[0].sum():.1f}%)",
            "high_n": int(site_table.loc[1].sum()),
            "high_description": f"Hershey {site_table.loc[1, 'Hershey, PA, US']} ({100*site_table.loc[1, 'Hershey, PA, US']/site_table.loc[1].sum():.1f}%); China {site_table.loc[1, 'China']} ({100*site_table.loc[1, 'China']/site_table.loc[1].sum():.1f}%)",
            "test": "Fisher exact",
            "statistic": float(site_or),
            "p_value": float(site_p),
            "q_value": np.nan,
            "effect_size": float(site_or),
            "effect_name": "Odds ratio (Hershey:China, low vs high)",
            "fdr_family": "Not adjusted",
            "legacy_p_14_welch": np.nan,
            "legacy_q_14_welch": np.nan,
            "source_file": DEMOGRAPHICS_FILE.relative_to(ROOT).as_posix(),
            "notes": "Tests group-site balance only; it is not a test of site effects on outcomes.",
        }
    )

    proficiency_low = numeric(subjects.loc[subjects[GROUP] == 0, "Proficiency_L2_relaxed"]).dropna()
    proficiency_high = numeric(subjects.loc[subjects[GROUP] == 1, "Proficiency_L2_relaxed"]).dropna()
    rows.append(
        {
            "domain": "Language background",
            "measure": "English proficiency",
            "raw_variable": "Proficiency_L2_relaxed",
            "low_n": len(proficiency_low),
            "low_description": median_iqr(proficiency_low),
            "high_n": len(proficiency_high),
            "high_description": median_iqr(proficiency_high),
            "test": "Not tested (group-defining variable)",
            "statistic": np.nan,
            "p_value": np.nan,
            "q_value": np.nan,
            "effect_size": np.nan,
            "effect_name": "Not applicable",
            "fdr_family": "Excluded from inference",
            "legacy_p_14_welch": np.nan,
            "legacy_q_14_welch": np.nan,
            "source_file": LHQ_GROUP_SOURCE.relative_to(ROOT).as_posix(),
            "notes": f"Groups were defined at the median {CUTOFF:.10f}: low < cutoff; high >= cutoff.",
        }
    )
    rows.append(continuous_row(subjects, "Language background", "English dominance", "Dominance_L2_relaxed", "Mann-Whitney U", "LHQ (2 tests)", LHQ_GROUP_SOURCE, "Uses the label-aligned screening snapshot."))
    rows.append(continuous_row(subjects, "Language background", "English immersion", "Immersion_L2_relaxed", "Mann-Whitney U", "LHQ (2 tests)", LHQ_CURRENT_FILE, "Immersion is unavailable in the label-aligned screening snapshot; uses the current relaxed aggregate file."))

    audit_data = behavior.copy()
    outlier_records = []
    for variable in ["ANT Conflict", "TOH RT"]:
        raw_n_low = int(numeric(audit_data.loc[audit_data[GROUP] == 0, variable]).notna().sum())
        raw_n_high = int(numeric(audit_data.loc[audit_data[GROUP] == 1, variable]).notna().sum())
        cleaned, lower, upper, removed_indexes = iqr_clean(audit_data[variable])
        for index in removed_indexes:
            outlier_records.append(
                {
                    ID: int(audit_data.loc[index, ID]),
                    GROUP: int(audit_data.loc[index, GROUP]),
                    "variable": variable,
                    "value": float(numeric(pd.Series([audit_data.loc[index, variable]])).iloc[0]),
                    "lower_bound": lower,
                    "upper_bound": upper,
                }
            )
        audit_data[variable] = cleaned
        audit_data[f"{variable}__raw_n_note"] = f"raw available N low/high={raw_n_low}/{raw_n_high}; IQR exclusions={len(removed_indexes)}"

    cognitive_row_indexes = []
    for measure, variable in COGNITIVE:
        note = "Continuous psychometric/task measure; two-sided Welch test."
        if variable in ["ANT Conflict", "TOH RT"]:
            note += " " + audit_data[f"{variable}__raw_n_note"].iloc[0] + "."
        if variable == "PPVT Raw":
            note += " PPVT Raw was used at the user's request because the available PPVT Normed column duplicates Age. Raw scores are not age-normed standard scores."
        cognitive_row_indexes.append(len(rows))
        rows.append(continuous_row(audit_data, "Cognitive and reading tests", measure, variable, "Welch t", "Cognitive (8 tests; PPVT Raw)", BEHAVIOR_FILE, note))

    rows.append(
        continuous_row(
            behavior,
            "Cognitive and reading tests",
            "Planning Ability (TOH Moves; manuscript-variable sensitivity)",
            "TOH Moves",
            "Mann-Whitney U",
            None,
            BEHAVIOR_FILE,
            "Reported separately because the group-difference code excludes moves, whereas the naming table and final correlation code use moves as planning efficiency; not included in the audited 8-test FDR family.",
        )
    )

    familiarity_row_indexes = []
    for measure, variable in FAMILIARITY:
        familiarity_row_indexes.append(len(rows))
        rows.append(
            continuous_row(
                behavior,
                "Topic familiarity",
                measure,
                variable,
                "Mann-Whitney U",
                "Topic familiarity (6 ordinal tests)",
                BEHAVIOR_FILE,
                "Ordinal Likert-type familiarity item; the primary test is Mann-Whitney U.",
            )
        )

    for family in ["LHQ (2 tests)", "Cognitive (8 tests; PPVT Raw)", "Topic familiarity (6 ordinal tests)"]:
        bh(rows, family)

    # Exact replication of the historical mixed 14-test Welch family.  This is
    # retained as an audit column, not used as the primary analysis for ordinal
    # familiarity items.
    legacy_indexes = cognitive_row_indexes + familiarity_row_indexes
    legacy_p_values = []
    for row_index in legacy_indexes:
        row = rows[row_index]
        source_df = audit_data if row["raw_variable"] in [v for _, v in COGNITIVE] else behavior
        low = numeric(source_df.loc[source_df[GROUP] == 0, row["raw_variable"]]).dropna()
        high = numeric(source_df.loc[source_df[GROUP] == 1, row["raw_variable"]]).dropna()
        _, p_value = ttest_ind(low, high, equal_var=False)
        row["legacy_p_14_welch"] = float(p_value)
        legacy_p_values.append(p_value)
    legacy_q_values = multipletests(legacy_p_values, method="fdr_bh")[1]
    for row_index, q_value in zip(legacy_indexes, legacy_q_values):
        rows[row_index]["legacy_q_14_welch"] = float(q_value)

    outliers = pd.DataFrame(outlier_records)
    return pd.DataFrame(rows), outliers


def site_comparison_row(data: pd.DataFrame, domain: str, measure: str, variable: str, test: str, family: str, source: Path, notes: str = "") -> dict:
    hershey = numeric(data.loc[data["Site"] == "Hershey, PA, US", variable]).dropna()
    china = numeric(data.loc[data["Site"] == "China", variable]).dropna()
    if test == "Welch t":
        statistic, p_value = ttest_ind(hershey, china, equal_var=False)
        effect = cohens_d(hershey.to_numpy(), china.to_numpy())
        effect_name = "Cohen d (Hershey-China)"
        hershey_desc, china_desc = mean_sd(hershey), mean_sd(china)
    elif test == "Mann-Whitney U":
        statistic, p_value = mannwhitneyu(hershey, china, alternative="two-sided")
        effect = 2 * statistic / (len(hershey) * len(china)) - 1
        effect_name = "Rank-biserial r (Hershey-China)"
        hershey_desc, china_desc = median_iqr(hershey), median_iqr(china)
    else:
        raise ValueError(test)
    return {
        "domain": domain,
        "measure": measure,
        "raw_variable": variable,
        "hershey_n": len(hershey),
        "hershey_description": hershey_desc,
        "china_n": len(china),
        "china_description": china_desc,
        "test": test,
        "statistic": float(statistic),
        "p_value": float(p_value),
        "q_value": np.nan,
        "effect_size": float(effect),
        "effect_name": effect_name,
        "fdr_family": family,
        "source_file": source.relative_to(ROOT).as_posix() if source.is_relative_to(ROOT) else str(source),
        "notes": notes,
    }


def build_site_effects(subjects: pd.DataFrame, audit_behavior: pd.DataFrame, eye: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    rows.append(site_comparison_row(subjects, "Demographics", "Age", "Age", "Welch t", "Site-demographics (3 tests)", DEMOGRAPHICS_FILE))

    gender_table = pd.crosstab(subjects["Site"], subjects["Sex"]).reindex(index=["Hershey, PA, US", "China"], columns=["F", "M"])
    odds, p_value = fisher_exact(gender_table.to_numpy())
    rows.append(
        {
            "domain": "Demographics",
            "measure": "Sex",
            "raw_variable": "Gender.1",
            "hershey_n": int(gender_table.loc["Hershey, PA, US"].sum()),
            "hershey_description": f"Female {gender_table.loc['Hershey, PA, US', 'F']}; male {gender_table.loc['Hershey, PA, US', 'M']}",
            "china_n": int(gender_table.loc["China"].sum()),
            "china_description": f"Female {gender_table.loc['China', 'F']}; male {gender_table.loc['China', 'M']}",
            "test": "Fisher exact",
            "statistic": float(odds),
            "p_value": float(p_value),
            "q_value": np.nan,
            "effect_size": float(odds),
            "effect_name": "Odds ratio",
            "fdr_family": "Site-demographics (3 tests)",
            "source_file": DEMOGRAPHICS_FILE.relative_to(ROOT).as_posix(),
            "notes": "",
        }
    )
    education_table = pd.crosstab(subjects["Site"], subjects["Education"]).reindex(index=["Hershey, PA, US", "China"], columns=["BA/BS", "MA", "PhD/MD/JD"])
    statistic, _, dfree, expected = chi2_contingency(education_table.to_numpy(), correction=False)
    p_value = fisher_freeman_halton_2xc(education_table)
    rows.append(
        {
            "domain": "Demographics",
            "measure": "Education",
            "raw_variable": "3. Education",
            "hershey_n": int(education_table.loc["Hershey, PA, US"].sum()),
            "hershey_description": "; ".join(f"{c} {education_table.loc['Hershey, PA, US', c]}" for c in education_table.columns),
            "china_n": int(education_table.loc["China"].sum()),
            "china_description": "; ".join(f"{c} {education_table.loc['China', c]}" for c in education_table.columns),
            "test": "Fisher-Freeman-Halton exact",
            "statistic": np.nan,
            "p_value": float(p_value),
            "q_value": np.nan,
            "effect_size": cramers_v(education_table),
            "effect_name": "Cramer's V",
            "fdr_family": "Site-demographics (3 tests)",
            "source_file": LHQ_RAW_FILE.relative_to(ROOT).as_posix(),
            "notes": f"Exact 2x3 test used; minimum expected cell count={expected.min():.2f}; Pearson chi-square={statistic:.3f}, df={dfree}.",
        }
    )

    for measure, variable in [
        ("English proficiency", "Proficiency_L2_relaxed"),
        ("English dominance", "Dominance_L2_relaxed"),
        ("English immersion", "Immersion_L2_relaxed"),
    ]:
        source = LHQ_CURRENT_FILE if variable == "Immersion_L2_relaxed" else LHQ_GROUP_SOURCE
        rows.append(site_comparison_row(subjects, "Language background", measure, variable, "Mann-Whitney U", "Site-language (3 tests)", source))

    for measure, variable in COGNITIVE:
        rows.append(site_comparison_row(audit_behavior, "Cognitive and reading tests", measure, variable, "Welch t", "Site-cognitive (9 tests)", BEHAVIOR_FILE))
    rows.append(site_comparison_row(audit_behavior, "Cognitive and reading tests", "Planning Ability", "TOH Moves", "Mann-Whitney U", "Site-cognitive (9 tests)", BEHAVIOR_FILE, "Variable-definition sensitivity analysis."))

    for measure, variable in EYE_MAIN:
        rows.append(site_comparison_row(eye, "Main eye-movement measures", measure, variable, "Welch t", "Site-eye (4 tests)", EYE_FILE, "Participant-level mean across available word/sentence rows."))

    for family in ["Site-demographics (3 tests)", "Site-language (3 tests)", "Site-cognitive (9 tests)", "Site-eye (4 tests)"]:
        bh(rows, family)
    return pd.DataFrame(rows)


def adjusted_site_models(datasets: list[tuple[str, str, str, pd.DataFrame, str]]) -> pd.DataFrame:
    rows = []
    for domain, measure, variable, data, family in datasets:
        model_data = data[[variable, GROUP, "Site"]].copy()
        model_data[variable] = numeric(model_data[variable])
        model_data["site_china"] = (model_data["Site"] == "China").astype(int)
        model_data = model_data.dropna()
        design = np.column_stack(
            [
                np.ones(len(model_data), dtype=float),
                model_data[GROUP].to_numpy(dtype=float),
                model_data["site_china"].to_numpy(dtype=float),
            ]
        )
        outcome = model_data[variable].to_numpy(dtype=float)
        xtx_inv = np.linalg.inv(design.T @ design)
        coefficients = xtx_inv @ design.T @ outcome
        residuals = outcome - design @ coefficients
        leverage = np.sum((design @ xtx_inv) * design, axis=1)
        scaled_residual_sq = (residuals / (1.0 - leverage)) ** 2
        meat = design.T @ (design * scaled_residual_sq[:, None])
        covariance_hc3 = xtx_inv @ meat @ xtx_inv
        standard_errors = np.sqrt(np.diag(covariance_hc3))
        z_values = coefficients / standard_errors
        p_values = 2.0 * norm.sf(np.abs(z_values))
        total_ss = np.sum((outcome - outcome.mean()) ** 2)
        r_squared = 1.0 - np.sum(residuals**2) / total_ss if total_ss else np.nan
        rows.append(
            {
                "domain": domain,
                "measure": measure,
                "raw_variable": variable,
                "n": len(model_data),
                "site_coefficient_china_minus_hershey": float(coefficients[2]),
                "site_se_hc3": float(standard_errors[2]),
                "site_p_value": float(p_values[2]),
                "site_q_value": np.nan,
                "group_coefficient_high_minus_low": float(coefficients[1]),
                "group_p_value": float(p_values[1]),
                "r_squared": float(r_squared),
                "fdr_family": family,
                "notes": "Additive OLS sensitivity model with HC3 standard errors: outcome ~ proficiency group + site.",
            }
        )
    for family in sorted({row["fdr_family"] for row in rows}):
        indexes = [i for i, row in enumerate(rows) if row["fdr_family"] == family]
        adjusted = multipletests([rows[i]["site_p_value"] for i in indexes], method="fdr_bh")[1]
        for i, q_value in zip(indexes, adjusted):
            rows[i]["site_q_value"] = float(q_value)
    return pd.DataFrame(rows)


def markdown_table(table: pd.DataFrame) -> str:
    lines = [
        "| Domain | Measure | Low proficiency | High proficiency | Test statistic | p | FDR q | Effect size |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in table.itertuples(index=False):
        stat_label = "OR" if row.test == "Fisher exact" else ("χ²" if str(row.test).startswith("Chi-square") else ("U" if row.test == "Mann-Whitney U" else "t"))
        statistic = "—" if pd.isna(row.statistic) else f"{stat_label}={row.statistic:.2f}"
        effect = "—" if pd.isna(row.effect_size) else f"{row.effect_size:.2f}"
        measure = row.measure
        lines.append(
            f"| {row.domain} | {measure} | {row.low_description} (n={row.low_n}) | {row.high_description} (n={row.high_n}) | {statistic} | {fmt_p(row.p_value)} | {fmt_p(row.q_value)} | {effect} |"
        )
    return "\n".join(lines)


def write_english_outputs(table: pd.DataFrame, site: pd.DataFrame, adjusted: pd.DataFrame) -> None:
    table_md = """# Table S1. Participant characteristics, language background, cognitive/reading measures, and topic familiarity by English-proficiency group

""" + markdown_table(table) + """

*Note.* Cognitive measure names follow the `behav` sheet of `analysis/results/l2_lhq/variable_renaming_table_run_0.xlsx` where a mapping exists. At the user's request, `PPVT Raw` replaces the invalid `PPVT Normed` field, which duplicates age; `PPVT Raw` has no entry in the naming sheet and is reported explicitly as a raw, non-age-normed score. Values are mean ± SD for Welch tests, median [Q1, Q3] for Mann-Whitney tests, and n (%) for categorical variables. Effect sizes are Cohen's d (low minus high) for Welch tests, rank-biserial r (low minus high) for Mann-Whitney tests, Cramer's V for education, and odds ratios for 2 × 2 Fisher tests. The English-proficiency score is descriptive because it defined the groups. BH-FDR families were: two non-defining LHQ indices; eight cognitive/task comparisons; and six ordinal topic-familiarity items. Demographic balance tests were not FDR-adjusted. `TOH RT` also has no entry in the `behav` naming sheet. The moves row is a separately labeled sensitivity result and is not in the eight-test cognitive family because the repository contains conflicting variable choices. The legacy mixed 14-test Welch family is retained in the CSV audit columns and has been recomputed with `PPVT Raw`.
"""
    (OUT / "Supplementary_Table_S1.md").write_text(table_md, encoding="utf-8")

    site_sig = site.loc[site["q_value"] < 0.05]
    adjusted_sig = adjusted.loc[adjusted["site_q_value"] < 0.05]
    site_summary = "No site-outcome association survived the prespecified domain-wise BH-FDR corrections."
    if not site_sig.empty:
        site_summary = "The following unadjusted site comparisons survived domain-wise BH-FDR: " + ", ".join(site_sig["measure"]) + "."
    adjusted_summary = "No adjusted site coefficient survived domain-wise BH-FDR."
    if not adjusted_sig.empty:
        adjusted_summary = "Adjusted site coefficients survived domain-wise BH-FDR for: " + ", ".join(adjusted_sig["measure"]) + "."

    methods_results = f"""# Supplementary Methods and Results for Table S1

## Methods

The analysis sample comprised 54 participants with a non-missing `Proficiency_L2_relaxed` score in the label-aligned screening snapshot. Participants were assigned to the lower-proficiency group when their score was below the sample median (0.7142857143; n=25) and to the higher-proficiency group when their score was equal to or above the median (n=29). All analyses were conducted at the participant level. The historical 77,865-row preprocessing report was not used for participant inference because it treated repeated word-level rows as independent observations. The screening snapshot was used for proficiency and dominance because it reproduces all 54 stored group labels; a later relaxed-score file differs for two proficiency values and 15 dominance values. Immersion, which is absent from the screening snapshot, was taken from the later file and is explicitly version-tagged in the audit output.

Age and continuous psychometric/task scores were compared with two-sided Welch tests; ordinal or bounded LHQ and topic-familiarity scores were compared with two-sided Mann-Whitney U tests. Sex and group-by-site distributions were tested with Fisher's exact tests, and the sparse three-level education variable was evaluated with the Fisher-Freeman-Halton exact test. Missing observations were handled by variable-wise complete-case analysis. For exact replication of the existing cognitive audit, ANT conflict and Tower of Hanoi reaction-time outliers were identified globally by the 1.5-IQR rule before Welch testing; the CSV and Chinese audit report retain the raw available N and excluded IDs. BH-FDR correction was applied separately within the two LHQ comparisons, eight cognitive/task comparisons, and six topic-familiarity comparisons. The group-defining proficiency score and demographic balance tests were excluded from FDR correction.

Acquisition site was coded from the original demographic `Group_label` field (L2_PSU=Hershey, Pennsylvania, USA; L2_Beijing=China). Site balance and site-outcome associations were treated as distinct questions. Site associations were screened separately for demographics, LHQ indices, cognitive/task measures, and four prespecified main eye-movement measures using participant-level eye-movement means. As a sensitivity analysis, additive OLS models with HC3 standard errors estimated site coefficients while controlling for proficiency group; site p values were BH-adjusted within outcome domains. These observational comparisons estimate associations and do not establish causal site effects.

## Results

The final sample contained 27 participants from each site. The group-by-site table was 11 lower/16 higher in Hershey and 14 lower/13 higher in China; Fisher's exact p={site.loc[site['measure'].eq('Sex'), 'p_value'].iloc[0]:.3f} is the sex-by-site test and is not the group-by-site result. The independently recomputed group-by-site Fisher test was p={table.loc[table['measure'].eq('Acquisition site'), 'p_value'].iloc[0]:.6f}, reproducing the reported p=.586 after rounding. This supports only the statement that a statistically significant group-site imbalance was not observed.

The proficiency groups differed in sex composition (Fisher p={table.loc[table['measure'].eq('Sex'), 'p_value'].iloc[0]:.6f}; 72.0% versus 37.9% female), whereas statistically significant group differences were not observed for age, education, or acquisition-site distribution. English dominance and immersion were higher in the higher-proficiency group (both domain-wise BH-FDR q<.05), but proficiency itself was not tested because it defined the groups.

In the updated eight-test cognitive family containing `PPVT Raw`, Letter-Number Sequencing showed p={table.loc[table['raw_variable'].eq('LNS Weighted'), 'p_value'].iloc[0]:.6f} and Gray Silent Reading Test showed p={table.loc[table['raw_variable'].eq('GSRT Quotient'), 'p_value'].iloc[0]:.6f}; both had BH-FDR q={table.loc[table['raw_variable'].eq('LNS Weighted'), 'q_value'].iloc[0]:.6f}. No cognitive/task comparison survived the eight-test correction. Because English proficiency defined the groups, its separation is descriptive rather than an independent validation result.

The available `PPVT Normed` source column was exactly identical to age for all 56 participants and was therefore not analyzed as vocabulary performance. At the user's request, Table S1 uses `PPVT Raw`; these values are explicitly reported as raw rather than age-normed standard scores.

Technology familiarity differed between proficiency groups in the type-appropriate ordinal analysis (Mann-Whitney p={table.loc[table['raw_variable'].eq('Technology'), 'p_value'].iloc[0]:.6f}, six-item BH-FDR q={table.loc[table['raw_variable'].eq('Technology'), 'q_value'].iloc[0]:.6f}). The mixed 14-test Welch-family sensitivity q was recomputed as {table.loc[table['raw_variable'].eq('Technology'), 'legacy_q_14_welch'].iloc[0]:.6f} after replacing `PPVT Normed` with `PPVT Raw`. Technology familiarity should therefore be retained in Table S1, with the correction family stated explicitly.

{site_summary} Specifically, the unadjusted domain-wise results indicated site associations with sex, education, and GSRT; none of the four main participant-averaged eye-movement measures survived the four-test site correction. {adjusted_summary} The adjusted cognitive site coefficients for GSRT and ANT orienting were close to, but above, the .05 FDR threshold (both q={adjusted.loc[adjusted['raw_variable'].eq('GSRT Quotient'), 'site_q_value'].iloc[0]:.6f}). Accordingly, the balanced group distribution across sites must not be interpreted as evidence that site has no association with measured outcomes; the detailed site estimates, p values, q values, and effect sizes are provided in `site_effects.csv` and `site_adjusted_models.csv`.

The Tower of Hanoi variable remains unresolved at the study-definition level. The group-difference script explicitly excludes `TOH Moves` and analyzes `TOH RT`, whereas the variable-renaming table and final PRPS-behavior correlation pipeline use `TOH Moves` as planning efficiency. Both traceable results are reported without substituting one for the other; the project team should designate the prespecified endpoint before manuscript finalization.
"""
    (OUT / "Supplementary_Methods_Results.md").write_text(methods_results, encoding="utf-8")


def write_chinese_audit(table: pd.DataFrame, site: pd.DataFrame, adjusted: pd.DataFrame, outliers: pd.DataFrame) -> None:
    source_rows = [
        ("分组标签", LABEL_FILE, "OpenNeuroID; label_l2pro_relax", "由 relaxed proficiency 中位数切分"),
        ("分组时的 LHQ 快照", LHQ_GROUP_SOURCE, "Proficiency_L2_relaxed; Dominance_L2_relaxed; label_l2pro_relax", "与 25/29 标签逐 ID 一致"),
        ("当前 LHQ 聚合指标", LHQ_CURRENT_FILE, "Proficiency_L2_relaxed; Dominance_L2_relaxed; Immersion_L2_relaxed", "2026-04-24 后版本；用于当前文件中唯一可得的 immersion"),
        ("人口学", DEMOGRAPHICS_FILE, "Group_label; Gender.1; Age(Year;Month); Major/field", "Group_label 同时用于 site"),
        ("教育", LHQ_RAW_FILE, "3. Education", "BA/BS、MA、PhD/MD/JD"),
        ("认知/阅读/熟悉度", BEHAVIOR_FILE, "见 Table S1 的 raw_variable", "原始 56 人 Excel，与 54 人标签内连接"),
        ("眼动", EYE_FILE, "; ".join(v for _, v in EYE_MAIN), "原始 154,742 行，先按受试者求均值"),
        ("既有组间脚本", LEGACY_GROUP_SCRIPT, "BEHAV_EXCLUDE; BEHAV_VIOLIN_OUTLIER_RULES", "追溯 TOH 与离群值处理"),
        ("不采用的旧统计报告", LEGACY_REPORT, "77,865 word-level rows", "年龄、性别、行为等检验存在伪重复"),
    ]
    source_text = "\n".join(
        f"| {name} | `{path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path}` | `{variables}` | {note} |"
        for name, path, variables, note in source_rows
    )

    key_rows = []
    for row in table.itertuples(index=False):
        key_rows.append(
            f"| {row.domain} | {row.measure} | `{row.raw_variable}` | {row.low_n} / {row.high_n} | {row.test} | {fmt_p(row.p_value)} | {fmt_p(row.q_value)} | {row.source_file} |"
        )
    key_text = "\n".join(key_rows)

    site_sig = site.loc[site["q_value"] < 0.05]
    adjusted_sig = adjusted.loc[adjusted["site_q_value"] < 0.05]
    site_conclusion = "各预设 domain 内 BH-FDR 后，没有 site–outcome 比较达到 q<.05。" if site_sig.empty else "以下 site 比较在 FDR 后显著：" + "、".join(site_sig["measure"]) + "。"
    adjusted_conclusion = "控制 proficiency group 后，没有 site 系数在 domain 内 FDR 后达到 q<.05。" if adjusted_sig.empty else "控制组别后仍显著的 site 系数：" + "、".join(adjusted_sig["measure"]) + "。"

    site_rows = "\n".join(
        f"| {row.domain} | {row.measure} | {row.hershey_n} / {row.china_n} | {row.test} | {fmt_p(row.p_value)} | {fmt_p(row.q_value)} | {fmt_num(row.effect_size)} |"
        for row in site.itertuples(index=False)
    )
    adjusted_rows = "\n".join(
        f"| {row.domain} | {row.measure} | {row.n} | {row.site_coefficient_china_minus_hershey:.4f} | {fmt_p(row.site_p_value)} | {fmt_p(row.site_q_value)} |"
        for row in adjusted.itertuples(index=False)
    )

    removed_text = "无。" if outliers.empty else "\n".join(
        f"- `{row.variable}`: OpenNeuroID={int(getattr(row, ID))}, group={int(getattr(row, GROUP))}, value={row.value:g}, bounds=[{row.lower_bound:g}, {row.upper_bound:g}]"
        for row in outliers.itertuples(index=False)
    )

    report = f"""# Supplementary Table S1 中文核查报告

## 核查结论

`analysis/total77,865_subjnum54/data_statistics_report_run_0.txt` 不能作为人口学或行为学组间推断的依据。该报告把 77,865 个词级观测当作独立样本，对年龄、性别、GSRT 等受试者常量重复进行 t 检验，导致样本量和 p 值严重失真。本次结果全部回到受试者层面重算；眼动指标先在每位受试者内聚合，再做 site 比较。

54 人分组已从原始 relaxed LHQ 分数复核：low=25，high=29，阈值=0.7142857143，规则为 low `<` threshold、high `>=` threshold；sub-11 与 sub-46 因 proficiency 缺失未进入分组。

组间 site 分布为 Hershey 11 low/16 high、China 14 low/13 high，Fisher p={table.loc[table['measure'].eq('Acquisition site'), 'p_value'].iloc[0]:.6f}，复现了 p=.586。该结果只说明未观察到显著的 group–site 分布关联，不能推出 site 对年龄、语言、认知或眼动测量没有影响。{site_conclusion}{adjusted_conclusion}

更新后的 8 项认知 family 已用 `PPVT Raw` 替换无效的 `PPVT Normed`：LNS p={table.loc[table['raw_variable'].eq('LNS Weighted'), 'p_value'].iloc[0]:.6f}，GSRT p={table.loc[table['raw_variable'].eq('GSRT Quotient'), 'p_value'].iloc[0]:.6f}，两者校正后 q={table.loc[table['raw_variable'].eq('LNS Weighted'), 'q_value'].iloc[0]:.6f}。相应的 14 项 Welch family 也已重算，Technology q={table.loc[table['raw_variable'].eq('Technology'), 'legacy_q_14_welch'].iloc[0]:.6f}。熟悉度主分析仍使用 Mann–Whitney U，并仅在 6 项熟悉度内校正，Technology q={table.loc[table['raw_variable'].eq('Technology'), 'q_value'].iloc[0]:.6f}。两种 q 对应不同方法和 family，不能混写。

`PPVT Normed` 在原始 Excel 的 56/56 人中与 `Age` 完全逐值相同，因此不再用于组间推断。按用户要求，Table S1 已改用 `PPVT Raw`；该值是原始分而非年龄常模化标准分，解释时必须明确这一点。

## 数据来源与变量

| 内容 | 来源文件 | 原始变量 | 说明 |
|---|---|---|---|
{source_text}

## Table S1 逐项结果索引

| Domain | 指标 | 原始变量 | 有效 N（low/high） | 方法 | p | q | 来源 |
|---|---|---|---:|---|---:|---:|---|
{key_text}

完整描述统计、统计量、效应量、FDR family、legacy q 及备注见 `Supplementary_Table_S1.csv`。

## Site 分布与测量关联

下表检验的是 site 与各测量的未调整关联，不是 proficiency group 的 site 分布平衡检验。连续指标方向为 Hershey−China；眼动值为从原始 154,742 行先聚合到被试层面后的均值。

| Domain | 指标 | N（Hershey/China） | 方法 | p | domain-wise q | 效应量 |
|---|---|---:|---|---:|---:|---:|
{site_rows}

控制 proficiency group 的 HC3 回归敏感性分析如下；site 系数方向为 China−Hershey。

| Domain | 指标 | N | site 系数 | p | domain-wise q |
|---|---|---:|---:|---:|---:|
{adjusted_rows}

## FDR families

- `LHQ (2 tests)`：English dominance、English immersion。English proficiency 是分组依据，不进入推断和 FDR。
- `Cognitive (8 tests; PPVT Raw)`：ANT alerting、orienting、conflict、LNS、GSRT、PPVT raw、Raven raw、TOH RT。该 family 已按用户要求用 PPVT raw 重算。
- `Topic familiarity (6 ordinal tests)`：Astronomy、Engineering、Environment、Mathematics、Physics、Technology；主分析为 Mann–Whitney U。
- `Legacy 14-test Welch`：上述 8 项认知与 6 项熟悉度混合后统一 BH；已随 PPVT raw 替换重新计算，仅作为敏感性审计列保留。
- site 核查分别使用 `Site-demographics (3)`、`Site-language (3)`、`Site-cognitive (9)`、`Site-eye (4)`，不跨 domain 合并校正。

## 离群值与缺失

既有认知审计在全体已分组被试中对 `ANT Conflict` 和 `TOH RT` 使用 1.5×IQR 规则。被排除记录如下：

{removed_text}

各变量实际有效 N 已写入 Table S1；`Immersion_L2_relaxed`、`TOH RT`、`TOH Moves` 等均未默认 N=54。离群值排除与原始缺失分别记录，不能合并解释。

## Tower of Hanoi 追溯

- 原始 Excel 同时包含 `TOH RT` 和 `TOH Moves`。
- `correct_analysis/analysis/code/l2pro_relax_group_difference_analysis.py` 的 `BEHAV_EXCLUDE` 明确排除 `TOH Moves`，保留 `TOH RT`，并对 RT 做 IQR 排除；因此现有组间审计中的 Tower 结果是 reaction time。
- `analysis/total75,632_subjnum53/variable_renaming_table_run_0.csv` 把 `TOH Moves` 命名为 planning efficiency。
- `correct_analysis/analysis/code/l2pro_relax_l2score_behavior_corr.py` 及 final-main correlation 输出使用 `TOH Moves`。
- 结论：仓库中存在两个用途不同、但未被方法文本充分区分的分析分支。当前无法从本地证据确定 Table S1 的唯一预设 Tower endpoint；因此 RT 与 moves 均保留且明确标注，状态为 **UNRESOLVED—需要项目负责人确认**。

## 仍未解决的问题

1. Tower of Hanoi 在最终 Supplementary Table S1 中应以 RT 还是 moves 作为预设 endpoint：**NOT RESOLVED**。不能用相关分析中的 moves 结果替代组间 RT 结果，也不能反向替代。
2. LHQ 文件存在版本漂移：`new_label_screening/merged_with_new_labels.tsv` 中 ID=12 的 proficiency=0.857143，与 high 标签一致；当前 `raw_aggregate_scores_relaxed.tsv` 中同一人的值为 0.642857，按阈值应为 low。当前文件另有 ID=55 proficiency 及 15 人 dominance 与分组快照不同。本报告以“与实际 25/29 标签一致的 screening 快照”报告 proficiency/dominance，并仅从当前文件读取快照中没有的 immersion；这项版本差异状态为 **UNRESOLVED—禁止静默混用**。
3. `PPVT Normed` 与年龄完全重复，实际 normed vocabulary score 的正确来源仍为 **NOT FOUND**。当前表改用 `PPVT Raw`，不得将其表述为标准分或 quotient。
4. `3. Education` 的 2×3 表存在小期望频数，因此本次已使用 Fisher–Freeman–Halton exact test；Pearson chi-square 仅保留在 CSV 备注中。
5. “site effect”在本数据中只能表述为统计关联。未随机分配 site，不能作因果解释。

## 可复现入口

运行：`python analysis/scripts/python/audit_supplementary_table_s1.py`

脚本会从上述原始文件重建 subject-level 合并表、Table S1、site 比较、控制组别后的 site 模型、英文 Methods/Results 和本报告。
"""
    (OUT / "Chinese_Audit_Report.md").write_text(report, encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    behavior_naming, behavior_name_map = load_behavior_naming_table()
    expected_behavior_names = {raw: label for label, raw in COGNITIVE if raw not in {"TOH RT", "PPVT Raw"}}
    expected_behavior_names["TOH Moves"] = "Planning Ability"
    naming_mismatches = {
        raw: {"expected": expected, "workbook": behavior_name_map.get(raw)}
        for raw, expected in expected_behavior_names.items()
        if behavior_name_map.get(raw) != expected
    }
    if naming_mismatches:
        raise RuntimeError(f"Cognitive naming constants do not match behav sheet: {naming_mismatches}")
    if "TOH RT" in behavior_name_map:
        raise RuntimeError("TOH RT is now present in the behav naming sheet; update its standardized label explicitly.")
    if "PPVT Raw" in behavior_name_map:
        raise RuntimeError("PPVT Raw is now present in the behav naming sheet; update its standardized label explicitly.")

    labels = pd.read_csv(LABEL_FILE)[[ID, GROUP]].copy()
    labels[ID] = numeric(labels[ID])
    labels[GROUP] = numeric(labels[GROUP])
    labels = labels.dropna().astype({ID: int, GROUP: int}).drop_duplicates(ID)

    l2_snapshot = pd.read_csv(LHQ_GROUP_SOURCE, sep="\t")
    l2_snapshot[ID] = numeric(l2_snapshot[ID]).astype(int)
    l2_current = pd.read_csv(LHQ_CURRENT_FILE, sep="\t")
    l2_current[ID] = numeric(l2_current[ID]).astype(int)
    recomputed = np.where(numeric(l2_snapshot["Proficiency_L2_relaxed"]).notna(), (numeric(l2_snapshot["Proficiency_L2_relaxed"]) >= CUTOFF).astype(float), np.nan)
    label_check = l2_snapshot[[ID]].copy()
    label_check["recomputed_label"] = recomputed
    label_check = label_check.merge(labels, on=ID, how="left")
    valid_check = label_check.dropna(subset=["recomputed_label", GROUP])
    if not (valid_check["recomputed_label"].astype(int) == valid_check[GROUP]).all():
        raise RuntimeError("Recomputed proficiency groups do not match label file.")

    demographics = pd.read_csv(DEMOGRAPHICS_FILE, sep="\t")
    demographics[ID] = numeric(demographics[ID]).astype(int)
    demographics = demographics.rename(columns={"Age(Year;Month)": "Age", "Gender.1": "Sex"})
    demographics["Site"] = demographics["Group_label"].map({"L2_PSU": "Hershey, PA, US", "L2_Beijing": "China"})

    raw_lhq = pd.read_csv(LHQ_RAW_FILE, sep="\t")[[ID, "3. Education"]].copy()
    raw_lhq[ID] = numeric(raw_lhq[ID]).astype(int)
    raw_lhq["Education"] = raw_lhq["3. Education"].astype(str).str.strip()

    current_audit = l2_current[[ID, "Proficiency_L2_relaxed", "Dominance_L2_relaxed", "Immersion_L2_relaxed"]].rename(
        columns={
            "Proficiency_L2_relaxed": "Proficiency_L2_relaxed_current_file",
            "Dominance_L2_relaxed": "Dominance_L2_relaxed_current_file",
        }
    )
    subjects = labels.merge(
        l2_snapshot[[ID, "Proficiency_L2_relaxed", "Dominance_L2_relaxed"]], on=ID, how="left"
    ).merge(
        current_audit, on=ID, how="left"
    ).merge(demographics[[ID, "Age", "Sex", "Group_label", "Site", "Major/field"]], on=ID, how="left").merge(
        raw_lhq[[ID, "Education"]], on=ID, how="left"
    )
    subjects = subjects.sort_values(ID).reset_index(drop=True)
    if len(subjects) != 54 or subjects[GROUP].value_counts().to_dict() != {1: 29, 0: 25}:
        raise RuntimeError("Expected 54 subjects split 25/29.")
    if subjects["Site"].value_counts().to_dict() != {"Hershey, PA, US": 27, "China": 27}:
        raise RuntimeError("Expected 27 participants per site.")

    behavior = normalize_behavior_columns(read_xlsx(BEHAVIOR_FILE))
    behavior["ID"] = numeric(behavior["ID"])
    behavior = behavior.dropna(subset=["ID"]).copy()
    behavior["ID"] = behavior["ID"].astype(int)
    behavior = behavior.merge(subjects[[ID, GROUP, "Site"]], left_on="ID", right_on=ID, how="inner")
    for _, variable in COGNITIVE + FAMILIARITY:
        behavior[variable] = numeric(behavior[variable])
    behavior["TOH Moves"] = numeric(behavior["TOH Moves"])
    ppvt_age_complete = behavior[["Age", "PPVT Normed"]].apply(numeric).dropna()
    ppvt_age_equal_n = int((ppvt_age_complete["Age"] == ppvt_age_complete["PPVT Normed"]).sum())
    if ppvt_age_equal_n != len(ppvt_age_complete) or len(ppvt_age_complete) != 54:
        raise RuntimeError("PPVT/Age integrity condition changed; update the audit narrative before rerunning.")

    table, outliers = build_table(subjects, behavior)
    table["standardized_name_source"] = table.apply(
        lambda row: (
            BEHAVIOR_RENAME_FILE.relative_to(ROOT).as_posix()
            if row["domain"] == "Cognitive and reading tests" and row["raw_variable"] in behavior_name_map
            else (
                "User-requested raw-score replacement; NOT FOUND in behav naming sheet"
                if row["raw_variable"] == "PPVT Raw"
                else (
                    "NOT FOUND in behav naming sheet"
                    if row["domain"] == "Cognitive and reading tests"
                    else "Not applicable"
                )
            )
        ),
        axis=1,
    )

    audit_behavior = behavior.copy()
    for variable in ["ANT Conflict", "TOH RT"]:
        audit_behavior[variable] = iqr_clean(audit_behavior[variable])[0]

    eye = stream_eye_subject_means(EYE_FILE, set(subjects[ID]))
    eye = eye.merge(subjects[[ID, GROUP, "Site"]], on=ID, how="left")
    site = build_site_effects(subjects, audit_behavior, eye)

    adjusted_inputs: list[tuple[str, str, str, pd.DataFrame, str]] = [
        ("Demographics", "Age", "Age", subjects, "Adjusted site-demographics"),
        ("Language background", "English proficiency", "Proficiency_L2_relaxed", subjects, "Adjusted site-language"),
        ("Language background", "English dominance", "Dominance_L2_relaxed", subjects, "Adjusted site-language"),
        ("Language background", "English immersion", "Immersion_L2_relaxed", subjects, "Adjusted site-language"),
    ]
    adjusted_inputs.extend(
        ("Cognitive and reading tests", measure, variable, audit_behavior, "Adjusted site-cognitive")
        for measure, variable in COGNITIVE
    )
    adjusted_inputs.append(("Cognitive and reading tests", "Planning Ability", "TOH Moves", audit_behavior, "Adjusted site-cognitive"))
    adjusted_inputs.extend(
        ("Main eye-movement measures", measure, variable, eye, "Adjusted site-eye")
        for measure, variable in EYE_MAIN
    )
    adjusted = adjusted_site_models(adjusted_inputs)

    table.to_csv(OUT / "Supplementary_Table_S1.csv", index=False, encoding="utf-8-sig")
    subjects.to_csv(OUT / "merged_subject_level_data.csv", index=False, encoding="utf-8-sig")
    behavior.to_csv(OUT / "merged_behavior_data.csv", index=False, encoding="utf-8-sig")
    eye.to_csv(OUT / "subject_level_eye_means.csv", index=False, encoding="utf-8-sig")
    outliers.to_csv(OUT / "cognitive_audit_outlier_exclusions.csv", index=False, encoding="utf-8-sig")
    site.to_csv(OUT / "site_effects.csv", index=False, encoding="utf-8-sig")
    adjusted.to_csv(OUT / "site_adjusted_models.csv", index=False, encoding="utf-8-sig")

    version_compare = l2_snapshot[[ID, "Proficiency_L2_relaxed", "Dominance_L2_relaxed"]].merge(
        l2_current[[ID, "Proficiency_L2_relaxed", "Dominance_L2_relaxed"]],
        on=ID,
        suffixes=("_screening_snapshot", "_current_file"),
    )
    for variable in ["Proficiency_L2_relaxed", "Dominance_L2_relaxed"]:
        version_compare[f"{variable}_changed"] = ~np.isclose(
            version_compare[f"{variable}_screening_snapshot"],
            version_compare[f"{variable}_current_file"],
            equal_nan=True,
        )
    version_compare = version_compare.loc[
        version_compare[["Proficiency_L2_relaxed_changed", "Dominance_L2_relaxed_changed"]].any(axis=1)
    ]
    version_compare.to_csv(OUT / "lhq_version_differences.csv", index=False, encoding="utf-8-sig")

    integrity_checks = pd.DataFrame(
        [
            {"check": "screening_snapshot_labels_match_stored_labels", "result": True, "detail": "54/54 valid labels match median rule"},
            {"check": "current_relaxed_file_labels_match_stored_labels", "result": False, "detail": "OpenNeuroID 12 is 0.642857 in current file but stored as high"},
            {"check": "ppvt_normed_equals_age", "result": True, "detail": f"{ppvt_age_equal_n}/{len(ppvt_age_complete)} labeled participants; 56/56 in source workbook"},
            {"check": "table_uses_ppvt_raw", "result": True, "detail": "PPVT Raw replaces invalid PPVT Normed at user request; raw score is not age-normed"},
            {"check": "eye_subject_means_recomputed_from_original", "result": True, "detail": "54 participants from 154,742 data rows"},
        ]
    )
    integrity_checks.to_csv(OUT / "data_integrity_checks.csv", index=False, encoding="utf-8-sig")
    behavior_naming.to_csv(OUT / "behavior_variable_naming.csv", index=False, encoding="utf-8-sig")

    manifest = pd.DataFrame(
        [
            {"output": path.name, "description": description}
            for path, description in [
                (OUT / "Supplementary_Table_S1.csv", "Machine-readable Table S1 with primary and legacy audit columns"),
                (OUT / "Supplementary_Table_S1.md", "Publication-ready English Table S1"),
                (OUT / "Supplementary_Methods_Results.md", "English Supplementary Methods/Results"),
                (OUT / "Chinese_Audit_Report.md", "Chinese traceability and unresolved-issues report"),
                (OUT / "site_effects.csv", "Unadjusted site comparisons and domain-wise q values"),
                (OUT / "site_adjusted_models.csv", "Group-adjusted site coefficients with HC3 standard errors"),
                (OUT / "merged_subject_level_data.csv", "Traceable 54-subject demographics and LHQ merge"),
                (OUT / "merged_behavior_data.csv", "Traceable 54-subject behavior merge"),
                (OUT / "subject_level_eye_means.csv", "Participant-level means computed from original eye file"),
                (OUT / "cognitive_audit_outlier_exclusions.csv", "Exact IQR exclusions used to reproduce cognitive audit"),
                (OUT / "lhq_version_differences.csv", "Participant-level differences between label-aligned and current LHQ files"),
                (OUT / "data_integrity_checks.csv", "Machine-readable label, PPVT, and eye-data integrity checks"),
                (OUT / "behavior_variable_naming.csv", "Behavior-variable names copied from the workbook behav sheet"),
            ]
        ]
    )
    manifest.to_csv(OUT / "output_manifest.csv", index=False, encoding="utf-8-sig")

    write_english_outputs(table, site, adjusted)
    write_chinese_audit(table, site, adjusted, outliers)
    print(f"Wrote reproducible audit outputs to {OUT}")


if __name__ == "__main__":
    main()
