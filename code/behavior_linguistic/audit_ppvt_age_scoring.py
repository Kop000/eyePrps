from __future__ import annotations

import csv
import hashlib
import math
from pathlib import Path
from typing import Any

import numpy as np
import openpyxl
from scipy import stats


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "analysis" / "results" / "ppvt_age_scoring_audit"

BEHAVIOR_FILE = ROOT / "analysis" / "data" / "L2behav_sort.xlsx"
UPSTREAM_BEHAVIOR_FILE = ROOT.parent / "data" / "L2" / "L2behav_sort.xlsx"
TMP_BEHAVIOR_FILE = ROOT / "analysis" / "tmp" / "L2behav_sort.xlsx"
LABEL_FILE = ROOT / "correct_analysis" / "data" / "aggregate" / "lhq_labels.csv"
PROFICIENCY_FILE = (
    ROOT
    / "correct_analysis"
    / "data"
    / "lable_relate"
    / "new_label_screening"
    / "merged_with_new_labels.tsv"
)

CUTOFF = 0.7142857142857143
AUDIT_DATE = "2026-11-03"

PEARSON_PRODUCT_URL = (
    "https://www.pearsonassessments.com/en-us/Store/Professional-Assessments/"
    "Academic-Learning/Peabody-Picture-Vocabulary-Test-%7C-Fourth-Edition/p/100000501"
)
PEARSON_QGLOBAL_URL = (
    "https://qglobal.pearsonclinical.com/qg/static/Product/es/PPVT-4/"
    "PPVT-4_Enter_Scores.htm"
)
PEARSON_REPORTS_URL = (
    "https://qglobal.pearsonclinical.com/qg/static/Product/es/PPVT-4/"
    "PPVT-4_Configure_Reports.htm"
)
PEARSON_TECHNICAL_URL = (
    "https://www.pearsonassessments.com/content/dam/school/global/clinical/us/"
    "assets/ppvt-4/ppvt-4-technical-report.pdf"
)
OPENNEURO_URL = "https://openneuro.org/datasets/ds003988"
PUBLISHED_METHODS_URL = "https://pmc.ncbi.nlm.nih.gov/articles/PMC12246224/"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_delimited(path: Path, delimiter: str) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle, delimiter=delimiter))


def read_workbook(path: Path) -> tuple[list[str], list[dict[str, Any]], dict[str, Any]]:
    workbook = openpyxl.load_workbook(path, data_only=False, read_only=False)
    sheet = workbook[workbook.sheetnames[0]]
    headers = [sheet.cell(1, column).value for column in range(1, sheet.max_column + 1)]
    records: list[dict[str, Any]] = []
    formula_cells: list[str] = []
    for row_number in range(2, sheet.max_row + 1):
        record = {
            str(headers[column - 1]): sheet.cell(row_number, column).value
            for column in range(1, sheet.max_column + 1)
        }
        record["_source_row"] = row_number
        records.append(record)
        for column in range(1, sheet.max_column + 1):
            cell = sheet.cell(row_number, column)
            if cell.data_type == "f":
                formula_cells.append(cell.coordinate)
    metadata = {
        "path": str(path.resolve()),
        "sha256": sha256(path),
        "sheet_names": "; ".join(workbook.sheetnames),
        "sheet_state": sheet.sheet_state,
        "rows_including_header": sheet.max_row,
        "columns": sheet.max_column,
        "formula_cell_count": len(formula_cells),
        "formula_cells": "; ".join(formula_cells),
        "hidden_row_count": sum(
            sheet.row_dimensions[row].hidden is True for row in sheet.row_dimensions
        ),
        "hidden_column_count": sum(
            sheet.column_dimensions[column].hidden is True
            for column in sheet.column_dimensions
        ),
        "defined_name_count": len(list(workbook.defined_names)),
        "created": str(workbook.properties.created or ""),
        "modified": str(workbook.properties.modified or ""),
    }
    workbook.close()
    return [str(value) for value in headers], records, metadata


def as_float(value: Any) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return math.nan
    return parsed if math.isfinite(parsed) else math.nan


def values_equal(left: Any, right: Any) -> bool:
    left_number = as_float(left)
    right_number = as_float(right)
    if math.isfinite(left_number) and math.isfinite(right_number):
        return left_number == right_number
    return str(left).strip().lower() == str(right).strip().lower()


def rows_match(
    left_headers: list[str],
    left: list[dict[str, Any]],
    right: list[dict[str, Any]],
) -> bool:
    if len(left) != len(right):
        return False
    return all(
        values_equal(left_row.get(column), right_row.get(column))
        for left_row, right_row in zip(left, right)
        for column in left_headers
    )


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    if not rows and not fieldnames:
        raise ValueError(f"Cannot infer columns for empty output: {path}")
    columns = fieldnames or list(rows[0])
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def welch_summary(values_low: np.ndarray, values_high: np.ndarray) -> dict[str, float]:
    n_low = len(values_low)
    n_high = len(values_high)
    mean_low = float(np.mean(values_low))
    mean_high = float(np.mean(values_high))
    sd_low = float(np.std(values_low, ddof=1))
    sd_high = float(np.std(values_high, ddof=1))
    variance_low = sd_low**2
    variance_high = sd_high**2
    se_squared = variance_low / n_low + variance_high / n_high
    se = math.sqrt(se_squared)
    df = se_squared**2 / (
        (variance_low / n_low) ** 2 / (n_low - 1)
        + (variance_high / n_high) ** 2 / (n_high - 1)
    )
    difference = mean_high - mean_low
    statistic = difference / se
    p_value = 2 * stats.t.sf(abs(statistic), df)
    critical = stats.t.ppf(0.975, df)
    pooled_sd = math.sqrt(
        ((n_low - 1) * variance_low + (n_high - 1) * variance_high)
        / (n_low + n_high - 2)
    )
    return {
        "n_low": n_low,
        "mean_low": mean_low,
        "sd_low": sd_low,
        "n_high": n_high,
        "mean_high": mean_high,
        "sd_high": sd_high,
        "effect_high_minus_low": difference,
        "se": se,
        "statistic": statistic,
        "df": df,
        "p_value": float(p_value),
        "ci95_low": difference - critical * se,
        "ci95_high": difference + critical * se,
        "cohens_d_high_minus_low": difference / pooled_sd,
    }


def ols_hc3(y: np.ndarray, x: np.ndarray) -> dict[str, Any]:
    xtx_inverse = np.linalg.inv(x.T @ x)
    beta = xtx_inverse @ x.T @ y
    fitted = x @ beta
    residuals = y - fitted
    leverage = np.einsum("ij,jk,ik->i", x, xtx_inverse, x)
    scaled_residuals = residuals / (1.0 - leverage)
    meat = x.T @ (x * np.square(scaled_residuals)[:, None])
    covariance_hc3 = xtx_inverse @ meat @ xtx_inverse
    df_residual = len(y) - x.shape[1]
    ss_total = float(np.sum(np.square(y - np.mean(y))))
    ss_residual = float(np.sum(np.square(residuals)))
    return {
        "beta": beta,
        "fitted": fitted,
        "residuals": residuals,
        "covariance_hc3": covariance_hc3,
        "se_hc3": np.sqrt(np.diag(covariance_hc3)),
        "df_residual": df_residual,
        "r_squared": 1.0 - ss_residual / ss_total,
        "adjusted_r_squared": 1.0
        - (ss_residual / df_residual) / (ss_total / (len(y) - 1)),
    }


def coefficient_summary(model: dict[str, Any], index: int) -> dict[str, float]:
    estimate = float(model["beta"][index])
    se = float(model["se_hc3"][index])
    df = int(model["df_residual"])
    statistic = estimate / se
    p_value = 2 * stats.t.sf(abs(statistic), df)
    critical = stats.t.ppf(0.975, df)
    return {
        "estimate": estimate,
        "se": se,
        "statistic": statistic,
        "df": df,
        "p_value": float(p_value),
        "ci95_low": estimate - critical * se,
        "ci95_high": estimate + critical * se,
    }


def prediction(model: dict[str, Any], design_row: np.ndarray) -> tuple[float, float]:
    estimate = float(design_row @ model["beta"])
    variance = float(design_row @ model["covariance_hc3"] @ design_row)
    return estimate, math.sqrt(max(variance, 0.0))


def fmt(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}"


def fmt_p(value: float) -> str:
    return "< .001" if value < 0.001 else f"= {value:.3f}".replace("0.", ".")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    headers, behavior_rows, behavior_metadata = read_workbook(BEHAVIOR_FILE)
    upstream_headers, upstream_rows, upstream_metadata = read_workbook(UPSTREAM_BEHAVIOR_FILE)
    tmp_headers, tmp_rows, tmp_metadata = read_workbook(TMP_BEHAVIOR_FILE)

    required = {"ID", "Age", "PPVT Raw", "PPVT Normed"}
    if not required.issubset(headers):
        raise RuntimeError(f"Missing required behavior columns: {sorted(required - set(headers))}")
    if headers != upstream_headers or headers != tmp_headers:
        raise RuntimeError("Behavior workbook headers differ across audited copies.")

    upstream_l2_rows = upstream_rows[-56:]
    current_is_upstream_l2_block = rows_match(headers, behavior_rows, upstream_l2_rows)
    tmp_matches_upstream = rows_match(headers, tmp_rows, upstream_rows)

    labels = {
        int(float(row["OpenNeuroID"])): row
        for row in read_delimited(LABEL_FILE, ",")
    }
    proficiency_rows = read_delimited(PROFICIENCY_FILE, "\t")
    proficiency = {
        int(float(row["OpenNeuroID"])): row
        for row in proficiency_rows
    }

    numeric_upstream_pairs = [
        (as_float(row["Age"]), as_float(row["PPVT Normed"])) for row in upstream_rows
    ]
    numeric_upstream_pairs = [
        pair for pair in numeric_upstream_pairs if all(math.isfinite(value) for value in pair)
    ]
    upstream_normed_non_numeric = sum(
        not math.isfinite(as_float(row["PPVT Normed"])) for row in upstream_rows
    )
    upstream_normed_missing_with_numeric_age = sum(
        math.isfinite(as_float(row["Age"]))
        and not math.isfinite(as_float(row["PPVT Normed"]))
        for row in upstream_rows
    )
    current_all_equal = all(
        values_equal(row["Age"], row["PPVT Normed"]) for row in behavior_rows
    )
    upstream_numeric_all_equal = all(age == normed for age, normed in numeric_upstream_pairs)

    analysis_records: list[dict[str, Any]] = []
    for row in behavior_rows:
        participant_id = int(float(row["ID"]))
        age = as_float(row["Age"])
        ppvt_raw = as_float(row["PPVT Raw"])
        ppvt_normed = as_float(row["PPVT Normed"])
        label_row = labels.get(participant_id, {})
        source_row = proficiency.get(participant_id, {})
        label_value = as_float(label_row.get("label_l2pro_relax"))
        proficiency_score = as_float(source_row.get("Proficiency_L2_relaxed"))
        included = math.isfinite(label_value) and math.isfinite(proficiency_score)
        group = ""
        if included:
            group = "High" if int(label_value) == 1 else "Low"
            expected = "High" if proficiency_score >= CUTOFF else "Low"
            if group != expected:
                raise RuntimeError(
                    f"Stored group and label-aligned proficiency disagree for ID {participant_id}."
                )
        analysis_records.append(
            {
                "participant_id": participant_id,
                "behavior_source_row": int(row["_source_row"]),
                "included_in_54_analysis": included,
                "exclusion_reason": "" if included else "Missing proficiency/group label",
                "proficiency_score_label_aligned": proficiency_score,
                "proficiency_group": group,
                "proficiency_cutoff": CUTOFF,
                "age_years_reported": age,
                "age_precision": "integer years only; month/day NOT FOUND",
                "date_of_birth": "NOT FOUND",
                "ppvt_test_date": "NOT FOUND",
                "ppvt_version": "PPVT-4 (dataset-level documentation; not row-level metadata)",
                "ppvt_form": "NOT FOUND",
                "ppvt_item_responses": "NOT FOUND",
                "ppvt_raw": ppvt_raw,
                "ppvt_normed_original": ppvt_normed,
                "ppvt_normed_equals_age": values_equal(age, ppvt_normed),
                "official_ppvt4_age_standard_score": "",
                "official_score_status": (
                    "NOT COMPUTED: official conversion table/Q-global output, exact age, "
                    "test date, and Form A/B unavailable"
                ),
                "official_score_source": "NOT FOUND",
                "sample_age_model_predicted_ppvt_raw": "",
                "age_adjusted_ppvt_raw_sample_based": "",
                "age_adjustment_label": "age-adjusted PPVT raw (sample-based); NOT an official normed score",
            }
        )

    included_records = [row for row in analysis_records if row["included_in_54_analysis"]]
    if len(included_records) != 54:
        raise RuntimeError(f"Expected 54 analysis participants, found {len(included_records)}.")
    if sum(row["proficiency_group"] == "Low" for row in included_records) != 25:
        raise RuntimeError("Expected 25 low-proficiency participants.")
    if sum(row["proficiency_group"] == "High" for row in included_records) != 29:
        raise RuntimeError("Expected 29 high-proficiency participants.")

    ages = np.array([float(row["age_years_reported"]) for row in included_records])
    raw_scores = np.array([float(row["ppvt_raw"]) for row in included_records])
    group_high = np.array(
        [1.0 if row["proficiency_group"] == "High" else 0.0 for row in included_records]
    )

    age_model_x = np.column_stack([np.ones(len(ages)), ages])
    age_model = ols_hc3(raw_scores, age_model_x)
    age_coefficient = coefficient_summary(age_model, 1)
    for row, fitted, residual in zip(
        included_records, age_model["fitted"], age_model["residuals"]
    ):
        row["sample_age_model_predicted_ppvt_raw"] = float(fitted)
        row["age_adjusted_ppvt_raw_sample_based"] = float(residual)

    low_mask = group_high == 0
    high_mask = group_high == 1
    raw_welch = welch_summary(raw_scores[low_mask], raw_scores[high_mask])
    residuals = np.asarray(age_model["residuals"])
    residual_welch = welch_summary(residuals[low_mask], residuals[high_mask])

    ancova_x = np.column_stack([np.ones(len(ages)), group_high, ages])
    ancova = ols_hc3(raw_scores, ancova_x)
    group_coefficient = coefficient_summary(ancova, 1)
    age_ancova_coefficient = coefficient_summary(ancova, 2)
    mean_age = float(np.mean(ages))
    low_adjusted_mean, low_adjusted_se = prediction(
        ancova, np.array([1.0, 0.0, mean_age])
    )
    high_adjusted_mean, high_adjusted_se = prediction(
        ancova, np.array([1.0, 1.0, mean_age])
    )

    centered_age = ages - mean_age
    interaction_x = np.column_stack(
        [np.ones(len(ages)), group_high, centered_age, group_high * centered_age]
    )
    interaction_model = ols_hc3(raw_scores, interaction_x)
    interaction_coefficient = coefficient_summary(interaction_model, 3)

    common = {
        "analysis_n": 54,
        "missing_ppvt_raw_n": 0,
        "outlier_exclusions_n": 0,
        "official_norm_status": "NOT COMPUTED",
    }
    comparison_rows: list[dict[str, Any]] = [
        {
            **common,
            "analysis_id": "official_ppvt4_age_standard_score",
            "outcome": "Official PPVT-4 age-based standard score",
            "status": (
                "NOT COMPUTED: verified official conversion table/Q-global score and required "
                "administration metadata unavailable"
            ),
            "method": "NOT APPLICABLE",
        },
        {
            **common,
            **raw_welch,
            "analysis_id": "ppvt_raw_unadjusted",
            "outcome": "PPVT Raw",
            "status": "Computed",
            "method": "Two-sided Welch's t-test; no missing-value or outlier exclusions",
        },
        {
            **common,
            **residual_welch,
            "analysis_id": "ppvt_raw_age_residual_welch",
            "outcome": "Age-adjusted PPVT raw (sample-based residual)",
            "status": "Computed; exploratory; not an official normed score",
            "method": (
                "Two-sided Welch's t-test on residuals from PPVT Raw ~ Age, fitted in the "
                "54-person analysis sample"
            ),
            "model_r_squared": age_model["r_squared"],
            "age_slope": age_coefficient["estimate"],
            "age_slope_hc3_p": age_coefficient["p_value"],
        },
        {
            **common,
            "analysis_id": "ppvt_raw_group_plus_age_ancova",
            "outcome": "PPVT Raw",
            "status": "Computed; age-adjusted group comparison",
            "method": "OLS: PPVT Raw ~ Proficiency Group + Age; HC3 robust SE; two-sided t test",
            "n_low": int(np.sum(low_mask)),
            "mean_low": low_adjusted_mean,
            "sd_low": "",
            "n_high": int(np.sum(high_mask)),
            "mean_high": high_adjusted_mean,
            "sd_high": "",
            "effect_high_minus_low": group_coefficient["estimate"],
            "se": group_coefficient["se"],
            "statistic": group_coefficient["statistic"],
            "df": group_coefficient["df"],
            "p_value": group_coefficient["p_value"],
            "ci95_low": group_coefficient["ci95_low"],
            "ci95_high": group_coefficient["ci95_high"],
            "cohens_d_high_minus_low": "",
            "model_r_squared": ancova["r_squared"],
            "adjusted_r_squared": ancova["adjusted_r_squared"],
            "age_slope": age_ancova_coefficient["estimate"],
            "age_slope_hc3_p": age_ancova_coefficient["p_value"],
            "reference_age_for_adjusted_means": mean_age,
            "low_adjusted_mean_hc3_se": low_adjusted_se,
            "high_adjusted_mean_hc3_se": high_adjusted_se,
            "group_by_age_interaction_sensitivity_p": interaction_coefficient["p_value"],
        },
    ]

    participant_columns = [
        "participant_id",
        "behavior_source_row",
        "included_in_54_analysis",
        "exclusion_reason",
        "proficiency_score_label_aligned",
        "proficiency_group",
        "proficiency_cutoff",
        "age_years_reported",
        "age_precision",
        "date_of_birth",
        "ppvt_test_date",
        "ppvt_version",
        "ppvt_form",
        "ppvt_item_responses",
        "ppvt_raw",
        "ppvt_normed_original",
        "ppvt_normed_equals_age",
        "official_ppvt4_age_standard_score",
        "official_score_status",
        "official_score_source",
        "sample_age_model_predicted_ppvt_raw",
        "age_adjusted_ppvt_raw_sample_based",
        "age_adjustment_label",
    ]
    write_csv(
        OUT / "PPVT_age_normed_or_adjusted_individual.csv",
        analysis_records,
        participant_columns,
    )
    comparison_columns = [
        "analysis_id",
        "outcome",
        "status",
        "method",
        "analysis_n",
        "n_low",
        "mean_low",
        "sd_low",
        "n_high",
        "mean_high",
        "sd_high",
        "effect_high_minus_low",
        "se",
        "statistic",
        "df",
        "p_value",
        "ci95_low",
        "ci95_high",
        "cohens_d_high_minus_low",
        "model_r_squared",
        "adjusted_r_squared",
        "age_slope",
        "age_slope_hc3_p",
        "reference_age_for_adjusted_means",
        "low_adjusted_mean_hc3_se",
        "high_adjusted_mean_hc3_se",
        "group_by_age_interaction_sensitivity_p",
        "missing_ppvt_raw_n",
        "outlier_exclusions_n",
        "official_norm_status",
    ]
    write_csv(OUT / "PPVT_group_comparison.csv", comparison_rows, comparison_columns)

    source_rows = []
    for role, path, metadata in [
        ("analysis source (56 L2 rows)", BEHAVIOR_FILE, behavior_metadata),
        ("upstream combined workbook (52 L1 + 56 L2 rows)", UPSTREAM_BEHAVIOR_FILE, upstream_metadata),
        ("workspace temporary copy of upstream workbook", TMP_BEHAVIOR_FILE, tmp_metadata),
    ]:
        source_rows.append({"role": role, **metadata})
    write_csv(OUT / "PPVT_source_workbook_inventory.csv", source_rows)

    code_reference_rows: list[dict[str, Any]] = []
    code_roots = [
        ROOT / "analysis" / "scripts",
        ROOT / "correct_analysis" / "analysis" / "code",
        ROOT / "src",
        ROOT / "baseline",
        ROOT / "gar",
        ROOT / "tools",
    ]
    searchable_extensions = {".py", ".r", ".m", ".sh", ".ipynb"}
    for code_root in code_roots:
        if not code_root.exists():
            continue
        for path in sorted(code_root.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in searchable_extensions:
                continue
            if path.resolve() == Path(__file__).resolve():
                continue
            try:
                lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                continue
            matching_lines = [
                index
                for index, line in enumerate(lines, start=1)
                if "ppvt" in line.lower() or "peabody picture vocabulary" in line.lower()
            ]
            if not matching_lines:
                continue
            matched_text = " ".join(lines[index - 1].strip() for index in matching_lines)
            fields = []
            if "ppvt raw" in matched_text.lower():
                fields.append("PPVT Raw")
            if "ppvt normed" in matched_text.lower():
                fields.append("PPVT Normed")
            code_reference_rows.append(
                {
                    "path": str(path.relative_to(ROOT)),
                    "line_numbers": ";".join(str(value) for value in matching_lines),
                    "ppvt_fields_referenced": "; ".join(fields) or "PPVT (generic)",
                    "computes_official_ppvt4_standard_score": False,
                    "note": (
                        "Reference/consumer only; no verified official PPVT-4 raw-to-age "
                        "conversion was found"
                    ),
                }
            )
    write_csv(
        OUT / "PPVT_project_code_reference_inventory.csv",
        code_reference_rows,
        [
            "path",
            "line_numbers",
            "ppvt_fields_referenced",
            "computes_official_ppvt4_standard_score",
            "note",
        ],
    )

    raw_min = float(np.min([row["ppvt_raw"] for row in analysis_records]))
    raw_max = float(np.max([row["ppvt_raw"] for row in analysis_records]))
    normed_equal_count = sum(row["ppvt_normed_equals_age"] for row in analysis_records)
    excluded_ids = [
        str(row["participant_id"])
        for row in analysis_records
        if not row["included_in_54_analysis"]
    ]

    integrity_report = f"""# PPVT data integrity audit

Audit date: {AUDIT_DATE}

## Decision

**The supplied `PPVT Normed` field is invalid and must not be treated as a PPVT-4 standard score.** It is an exact duplicate of `Age`, not a derived psychometric score. An official PPVT-4 age-based standard score was **NOT COMPUTED**, because the repository does not contain a verified official raw-to-standard conversion table or Q-global score report, and it also lacks the PPVT form and exact chronological age at testing.

The defensible outcomes generated by this audit are therefore `PPVT Raw` and the explicitly exploratory **age-adjusted PPVT raw (sample-based)** residual/ANCOVA results.

## Source-file checks

| File | Role | Rows | SHA-256 |
|---|---|---:|---|
| `{BEHAVIOR_FILE.relative_to(ROOT)}` | Current L2 behavior table | 56 | `{behavior_metadata['sha256']}` |
| `{UPSTREAM_BEHAVIOR_FILE}` | Upstream combined behavior table | 108 | `{upstream_metadata['sha256']}` |
| `{TMP_BEHAVIOR_FILE.relative_to(ROOT)}` | Workspace copy of upstream table | 108 | `{tmp_metadata['sha256']}` |

- The current 56-row workbook has one visible sheet, 24 columns, no formulas, no hidden rows/columns, and no defined names.
- In the current L2 table, `{normed_equal_count}/56` rows satisfy `PPVT Normed == Age` exactly.
- In the 108-row upstream workbook, all `{len(numeric_upstream_pairs)}` rows with numeric `PPVT Normed` values satisfy `PPVT Normed == Age`. The other `{upstream_normed_non_numeric}` `PPVT Normed` cells are `n/a`; in all `{upstream_normed_missing_with_numeric_age}` of those rows, `Age` remains numeric. Those same records have unavailable PPVT raw data.
- The current 56-row table is an exact cell-for-cell match to the final 56 rows of the 108-row upstream workbook: **{current_is_upstream_l2_block}**.
- `analysis/tmp/L2behav_sort.xlsx` is byte-for-byte identical to the upstream workbook: **{sha256(TMP_BEHAVIOR_FILE) == sha256(UPSTREAM_BEHAVIOR_FILE)}**; its parsed rows also match: **{tmp_matches_upstream}**.
- The workbook stores literal values rather than formulas. Thus the duplication was already present in the upstream workbook and was not created by the current audit or by a formula-recalculation problem.

## Likely error origin

The evidence is most consistent with a historical spreadsheet export, column mapping, or copy/paste error in which `Age` was written into the `PPVT Normed` column. The exact generating file/script was **NOT FOUND**. Repository-wide code review found many downstream consumers of `PPVT Normed`, but no preprocessing code that computes an official PPVT-4 standard score or assigns `PPVT Normed = Age`.

`PPVT_project_code_reference_inventory.csv` records every PPVT reference found in the active source/preprocessing roots (`analysis/scripts`, `correct_analysis/analysis/code`, `src`, `baseline`, `gar`, and `tools`), with file and line numbers. Generated result archives and logs were excluded from this code inventory.

Important downstream examples:

- `correct_analysis/analysis/code/l2pro_relax_group_difference_analysis.py` reads `analysis/data/L2behav_sort.xlsx`, excludes `PPVT Raw`, and consequently retained the invalid `PPVT Normed` field in its legacy behavior-variable set.
- `analysis/scripts/python/correlations/reduced_corr_heatmap.py` explicitly removed `PPVT Raw` in favor of `PPVT Normed`, describing the latter as age-standardized. That assumption is contradicted by the source values.
- `src/baseline.py`, `src/data.py`, `src/bs.py`, and related legacy modules consume `PPVT Normed` but do not derive or validate it.
- The newer Supplementary Table S1 audit uses `PPVT Raw` after the duplication was identified.

## Participant and administration metadata

The participant-level output contains all 56 L2 rows. The 54-person manuscript sample comprises 25 Low- and 29 High-proficiency participants; IDs {', '.join(excluded_ids)} lack an analyzable proficiency/group value and are flagged rather than silently removed.

| Required field | Availability |
|---|---|
| Participant ID | Available (`ID`/`OpenNeuroID`) |
| Age | Available only as integer years; month/day precision NOT FOUND |
| PPVT Raw | Available for 56/56; range {raw_min:.0f}–{raw_max:.0f} |
| PPVT Normed | Present but invalid; duplicates Age |
| Date of birth | NOT FOUND |
| PPVT test date | NOT FOUND |
| Form A/B | NOT FOUND |
| Item-level responses/basal/ceiling records | NOT FOUND |
| Row-level test version | NOT FOUND |

The demographics column is labelled `Age(Year;Month)`, but all retained values are integers and no month component is encoded. Therefore exact chronological age cannot be reconstructed, and any effect of month-level age on an official conversion cannot be quantified from these files.

## Test-version and raw-score verification

The dataset documentation identifies the measure as **PPVT-4**, and the published Reading Brain Project methods describe PPVT IV as 228 items in 19 sets, scored one point per correct item for a 0–228 total. Pearson's Q-global documentation likewise accepts PPVT-4 raw scores from 0 to 228. The observed raw-score range ({raw_min:.0f}–{raw_max:.0f}) is compatible with PPVT-4, but compatibility does not independently prove administration integrity. Because item responses and Form A/B are absent, the basal/ceiling application and individual raw totals cannot be independently recomputed.

Sources:

- [OpenNeuro L2 Adults dataset]({OPENNEURO_URL})
- [Published Reading Brain Project methods]({PUBLISHED_METHODS_URL})
- [Pearson Q-global PPVT-4 score entry]({PEARSON_QGLOBAL_URL})

## Official norm search and stopping rule

Pearson states that PPVT-4 provides age- and grade-based standard scores (M = 100, SD = 15), and that scoring may be performed using the Examiner's Manual or Q-global. The public technical report describes the norm sample and score scale but does **not** provide the complete copyrighted raw-score-by-age/form conversion tables. The official manual is a qualification-level-B commercial resource, and no licensed manual table or Q-global export was found in the project.

Consequently, no official age-based standard score can be recovered reproducibly from the available materials. This audit did not use PPVT-III, PPVT-5, web examples, interpolation, sample z scores, or an inferred conversion formula.

Official sources:

- [Pearson PPVT-4 product/manual page]({PEARSON_PRODUCT_URL})
- [Pearson PPVT-4 technical report]({PEARSON_TECHNICAL_URL})
- [Pearson Q-global PPVT-4 score entry]({PEARSON_QGLOBAL_URL})
- [Pearson Q-global PPVT-4 report configuration]({PEARSON_REPORTS_URL})

## Reproducibility

Run from the repository root:

```powershell
python analysis/scripts/python/audit_ppvt_age_scoring.py
```

The script reads but does not modify any source workbook.
"""
    (OUT / "PPVT_data_integrity_audit.md").write_text(integrity_report, encoding="utf-8")

    raw_result = raw_welch
    residual_result = residual_welch
    scoring_report = f"""# PPVT-4 scoring and age-adjustment report

## Status of the requested score

**Official PPVT-4 age-based standard score: NOT COMPUTED.** A verified Pearson conversion table/Q-global result and necessary administration metadata were not available. The column originally named `PPVT Normed` is invalid because it duplicates age for every L2 participant.

The outputs below are either observed raw scores or sample-based regression adjustments. None is an official PPVT-4 normed score.

## Analysis sample and missing data

- Source L2 rows audited: 56.
- Manuscript analysis sample: 54 (Low proficiency n = 25; High proficiency n = 29).
- PPVT Raw missingness in the 54-person sample: 0.
- Outlier deletion or imputation: none.
- Age precision: integer years only.

## Results

### Unadjusted PPVT Raw

Low proficiency: n = {raw_result['n_low']}, M = {fmt(raw_result['mean_low'], 2)}, SD = {fmt(raw_result['sd_low'], 2)}. High proficiency: n = {raw_result['n_high']}, M = {fmt(raw_result['mean_high'], 2)}, SD = {fmt(raw_result['sd_high'], 2)}. The high-minus-low difference was {fmt(raw_result['effect_high_minus_low'], 2)} raw-score points (95% CI [{fmt(raw_result['ci95_low'], 2)}, {fmt(raw_result['ci95_high'], 2)}]), Welch t({fmt(raw_result['df'], 2)}) = {fmt(raw_result['statistic'], 3)}, p {fmt_p(raw_result['p_value'])}, Cohen's d = {fmt(raw_result['cohens_d_high_minus_low'], 3)}.

### Sample-based age residual

Across the 54-person sample, the age-only model `PPVT Raw ~ Age` had R² = {fmt(age_model['r_squared'], 3)}. The age slope was {fmt(age_coefficient['estimate'], 3)} raw-score points/year (HC3 SE = {fmt(age_coefficient['se'], 3)}, t({age_coefficient['df']}) = {fmt(age_coefficient['statistic'], 3)}, p {fmt_p(age_coefficient['p_value'])}).

The resulting residual is labelled **age-adjusted PPVT raw (sample-based)**. Low proficiency: M = {fmt(residual_result['mean_low'], 2)}, SD = {fmt(residual_result['sd_low'], 2)}; High proficiency: M = {fmt(residual_result['mean_high'], 2)}, SD = {fmt(residual_result['sd_high'], 2)}. The high-minus-low residual difference was {fmt(residual_result['effect_high_minus_low'], 2)} (95% CI [{fmt(residual_result['ci95_low'], 2)}, {fmt(residual_result['ci95_high'], 2)}]), Welch t({fmt(residual_result['df'], 2)}) = {fmt(residual_result['statistic'], 3)}, p {fmt_p(residual_result['p_value'])}, Cohen's d = {fmt(residual_result['cohens_d_high_minus_low'], 3)}.

### Age-covariate group comparison

In `PPVT Raw ~ Proficiency Group + Age`, the HC3-adjusted high-minus-low coefficient was {fmt(group_coefficient['estimate'], 2)} points (SE = {fmt(group_coefficient['se'], 2)}, 95% CI [{fmt(group_coefficient['ci95_low'], 2)}, {fmt(group_coefficient['ci95_high'], 2)}]), t({group_coefficient['df']}) = {fmt(group_coefficient['statistic'], 3)}, p {fmt_p(group_coefficient['p_value'])}. At the sample mean age of {fmt(mean_age, 2)} years, adjusted means were {fmt(low_adjusted_mean, 2)} (Low) and {fmt(high_adjusted_mean, 2)} (High). Model R² = {fmt(ancova['r_squared'], 3)}, adjusted R² = {fmt(ancova['adjusted_r_squared'], 3)}. A sensitivity model found a group-by-age interaction p {fmt_p(interaction_coefficient['p_value'])}; this diagnostic was not used to redefine the prespecified additive model.

## SCI-ready reporting recommendation

Use **PPVT-4 raw score** as the primary vocabulary measure and adjust for age in the inferential model. Do not report the supplied `PPVT Normed` column. Do not call the residual a standard, standardized, normed, age-equivalent, or Pearson score.

Suggested Methods text:

> English receptive vocabulary was assessed using the Peabody Picture Vocabulary Test, Fourth Edition (PPVT-4). The supplied age-normed field was excluded after a data-integrity audit showed that it exactly duplicated chronological age. Because the official PPVT-4 raw-to-age conversion table, administration form, and exact age at testing were unavailable, official age-based standard scores could not be reconstructed. We therefore analyzed PPVT-4 raw scores and estimated the proficiency-group effect using an OLS model including age in years as a covariate, with HC3 heteroskedasticity-robust standard errors. A sample-based age-residual score was additionally examined as an exploratory sensitivity measure; it was not interpreted as an official PPVT-4 normed score.

Suggested Results text:

> PPVT-4 raw scores were higher in the high-proficiency group (M = {fmt(raw_result['mean_high'], 2)}, SD = {fmt(raw_result['sd_high'], 2)}) than in the low-proficiency group (M = {fmt(raw_result['mean_low'], 2)}, SD = {fmt(raw_result['sd_low'], 2)}), Welch t({fmt(raw_result['df'], 2)}) = {fmt(raw_result['statistic'], 2)}, p {fmt_p(raw_result['p_value'])}, d = {fmt(raw_result['cohens_d_high_minus_low'], 2)}. This difference remained after adjustment for age (adjusted high-minus-low difference = {fmt(group_coefficient['estimate'], 2)} points, 95% CI [{fmt(group_coefficient['ci95_low'], 2)}, {fmt(group_coefficient['ci95_high'], 2)}]; HC3 t({group_coefficient['df']}) = {fmt(group_coefficient['statistic'], 2)}, p {fmt_p(group_coefficient['p_value'])}).

If the research team later obtains authorized PPVT-4 scoring access, rescore each administration using the original Form A/B, date of birth, test date, and raw/item record in Pearson Q-global or the official Examiner's Manual. Preserve the resulting Pearson report/export as provenance and rerun this script only after adding a separately validated official-score input; do not overwrite the source workbook.

## Output definitions

- `PPVT_age_normed_or_adjusted_individual.csv`: all 56 L2 rows; 54 analysis participants are flagged. Official-score cells are deliberately blank and accompanied by a `NOT COMPUTED` status. Residuals are available only for the 54-person analysis sample.
- `PPVT_group_comparison.csv`: official-score non-result plus raw, residual, and age-covariate comparisons.
- `PPVT_source_workbook_inventory.csv`: audited workbook hashes and structural metadata.
- `PPVT_project_code_reference_inventory.csv`: PPVT references in active source/preprocessing code.
- Reproducible script: `analysis/scripts/python/audit_ppvt_age_scoring.py`.
"""
    (OUT / "PPVT_scoring_report.md").write_text(scoring_report, encoding="utf-8")

    print(f"Wrote PPVT audit outputs to: {OUT}")
    print(
        f"Raw Welch: t={raw_welch['statistic']:.6f}, df={raw_welch['df']:.6f}, "
        f"p={raw_welch['p_value']:.9g}"
    )
    print(
        f"Age-adjusted group coefficient: b={group_coefficient['estimate']:.6f}, "
        f"HC3 t={group_coefficient['statistic']:.6f}, p={group_coefficient['p_value']:.9g}"
    )


if __name__ == "__main__":
    main()
