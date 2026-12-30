"""Consolidate Layer 1 results into JSON, HTML and DOCX with a grounded LLM overview."""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote

from layer1 import find_manifest, percentage
from layer1_llm import DEFAULT_MODEL, load_profile, request_groq, token_usage
from unit_metadata import require_confirmed_metadata, metadata_path


def pick(record: dict[str, Any], *names: str) -> dict[str, Any]:
    return {name: record[name] for name in names if name in record}


def relative_file(value: str | Path | None, folder: Path, storage_root: Path) -> str | None:
    if not value:
        return None
    path = Path(value).resolve()
    if not path.is_relative_to(storage_root.resolve()) or not path.is_file():
        return None
    return Path(os.path.relpath(path, folder)).as_posix()


def column_index(report: dict[str, Any], field: str = "columns", name: str = "name") -> dict[str, Any]:
    return {column[name]: column for column in report.get(field, [])}


def temporal_summary(series: dict[str, Any], folder: Path, storage_root: Path) -> dict[str, Any]:
    result = pick(series, "source_columns", "date_format", "clock_encoding", "total_rows", "valid_timestamp_rows",
                  "missing_component_rows", "invalid_timestamp_rows", "distinct_timestamps", "duplicate_timestamp_rows", "out_of_order_rows",
                  "start_time", "end_time", "sampling_period_count", "total_expected_observations", "total_missing_observations",
                  "total_off_grid_observations", "largest_gap", "comment", "missing_temporal_values")
    result["frequency_transitions"] = series["frequency_transitions"]
    result["sampling_periods"] = [pick(period, "period", "start_time", "end_time", "recording_interval", "frequency_evidence",
        "expected_observations", "actual_observations", "missing_observations", "missing_percentage", "off_grid_observations",
        "observation_count_shortfall", "irregular_interval_count", "comment") | {
            "missing_range_count": len(period["missing_timestamp_ranges"]), "recording_shift_count": len(period["recording_time_shifts"])}
        for period in series["sampling_periods"]]
    result["recording_interval_plot"] = relative_file(series.get("recording_interval_plot"), folder, storage_root)
    return result


def build_summary(manifest_path: Path, storage_root: Path) -> dict[str, Any]:
    dataset_id = manifest_path.stem
    folder = storage_root / "layer1" / "profiling" / dataset_id
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    integrity_file = storage_root / "layer1" / "integrity" / f"{dataset_id}.json"
    integrity = json.loads(integrity_file.read_text(encoding="utf-8"))
    if manifest.get("dataset_id") != dataset_id or manifest.get("status") != "complete" or integrity.get("dataset_id") != dataset_id or integrity.get("status") != "passed":
        raise ValueError("A completed Layer 0 import and passing Layer 1 integrity report are required.")
    structural = load_profile(folder, dataset_id, "structural")
    completeness = load_profile(folder, dataset_id, "completeness")
    statistical = load_profile(folder, dataset_id, "statistical")
    features = load_profile(folder, dataset_id, "feature_selection")
    distribution = load_profile(folder / "distribution", dataset_id, "distribution")
    temporal = load_profile(folder / "time_series", dataset_id, "time_series")
    qc = load_profile(folder, dataset_id, "quality_control")
    metadata = require_confirmed_metadata(storage_root, dataset_id)
    rows = structural["row_count"]
    if any(count != rows for count in (manifest["counts"]["prepared_rows"], completeness["row_count"], statistical["dataset_statistics"]["total_rows"], qc["total_rows"])):
        raise ValueError("The completed reports disagree on the dataset row count. Regenerate Layer 1 reports.")
    complete_by_name = column_index(completeness)
    stats_by_name = column_index(statistical, "numerical_columns")
    feature_by_name = column_index(features, "decisions", "column")
    distribution_by_name = column_index(distribution)
    qc_by_name = column_index(qc, "columns", "column")
    source_names = {column["name"] for column in structural["columns"] if not column["internal_column"]}
    if source_names != set(complete_by_name) or source_names != set(feature_by_name) or set(qc_by_name) != set(qc["analyzed_columns"]) or not set(qc_by_name) <= source_names:
        raise ValueError("The completed reports disagree on source or QC columns.")
    columns = []
    for column in structural["columns"]:
        if column["internal_column"]:
            continue
        name = column["name"]
        unit = metadata["columns"][name]
        item = {"name": name, "structure": column, "completeness": complete_by_name[name], "feature": feature_by_name[name],
                "unit": pick(unit, "parameter", "source_unit", "canonical_unit", "status", "identified_from", "qc_required",
                             "python_validation_status", "human_confirmation_status", "llm_validation_status"),
                "statistics": stats_by_name.get(name)}
        if name in distribution_by_name:
            dist = distribution_by_name[name]
            item["distribution"] = pick(dist, "status", "valid_numeric_count", "excluded_value_count", "minimum", "maximum", "mean", "median",
                "range", "quantiles", "interquartile_range", "around_mean", "around_median", "skewness", "skew_direction", "kurtosis", "outliers", "normality")
            item["distribution"]["plots"] = {key: relative_file(value, folder, storage_root) for key, value in dist.get("plots", {}).items()}
        if name in qc_by_name:
            measurement = qc_by_name[name]
            item["quality_control"] = pick(measurement, "parameter", "unit_conversion", "statistics", "temporal_observation_count",
                "rolling_baseline_evaluated_count", "point_issue_counts", "point_issue_percentages", "affected_rows", "affected_percentage",
                "warning_error_rows", "warning_error_percentage", "largest_absolute_rate_of_change", "period_counts", "comment")
            item["quality_control"]["plot"] = relative_file(measurement.get("plot"), folder, storage_root)
        columns.append(item)
    reports = {"Import manifest": manifest_path, "Persistent unit metadata": metadata_path(storage_root, dataset_id), "Integrity verification": integrity_file}
    reports.update({label: folder / path for label, path in {
        "Structural profile": "structural.json", "Completeness profile": "completeness.json", "Statistical profile": "statistical.json",
        "Feature selection": "feature_selection.json", "Distribution analysis": "distribution/distribution.json",
        "Time-series analysis": "time_series/time_series.json", "Time-series interpretation": "time_series/interpretation.json",
        "Measurement QC": "quality_control.json", "Exact QC issue records": "quality_control/issue_records.jsonl", "Rolling QC metrics": "quality_control/rolling_metrics.jsonl"}.items()})
    references = {label: path for label, value in reports.items() if (path := relative_file(value, folder, storage_root))}
    completeness_summary = {key: value for key, value in completeness.items() if key not in {"columns", "dataset_id", "created_utc", "structural_report", "parquet_file", "status", "report_path"}}
    time_series = [temporal_summary(series, folder, storage_root) for series in temporal["series"]]
    quality = pick(qc, "settings", "total_rows", "analyzed_column_count", "unit_confirmation_status", "point_issue_counts", "period_counts",
                   "unique_affected_rows", "affected_rows_percentage", "unique_warning_error_rows", "warning_error_rows_percentage", "temporal_source", "comment")
    has_missing = completeness_summary["total_missing_cells"] > 0 or quality.get("point_issue_counts", {}).get("missing_value", 0) > 0
    has_timing_issues = any((series.get("total_missing_observations") or 0) or (series.get("total_off_grid_observations") or 0) or series.get("invalid_timestamp_rows") or series.get("missing_component_rows") or series.get("duplicate_timestamp_rows") or series.get("out_of_order_rows") for series in time_series)
    ready = rows > 0 and qc["analyzed_column_count"] > 0
    return {
        "dataset_id": dataset_id, "created_utc": datetime.now(timezone.utc).isoformat(), "status": "complete",
        "dataset": {**pick(manifest["source"], "filename", "size_bytes", "sha256", "format"), "row_count": rows,
                    "source_column_count": structural["source_column_count"], "prepared_column_count": structural["column_count"], "import_counts": manifest["counts"], "import_warnings": manifest.get("warnings", [])},
        "integrity": {"status": integrity["status"], "checks": {key: value["status"] for key, value in integrity["comparisons"].items()}},
        "structure": {"mixed_type_columns": structural["mixed_type_columns"], "numeric_type_policy": structural.get("numeric_type_policy")},
        "completeness": completeness_summary, "dataset_statistics": statistical["dataset_statistics"],
        "feature_selection": {"action_counts": features["action_counts"], "retained": [name for name in feature_by_name if feature_by_name[name]["action"] == "retain"],
            "excluded": [name for name in feature_by_name if feature_by_name[name]["action"] == "exclude"], "review": [name for name in feature_by_name if feature_by_name[name]["action"] == "review"],
            "temporal": [name for name in feature_by_name if feature_by_name[name].get("temporal_component", "none") != "none"]},
        "unit_confirmation": {"status": metadata["status"], "qc_scope": metadata.get("qc_confirmation_scope", qc["analyzed_columns"]), "pending_columns": metadata.get("pending_columns", [])},
        "distribution": {"analyzed_column_count": distribution["analyzed_column_count"], "skipped_columns": distribution.get("skipped_columns", []), "plot_and_normality_sample_limit": distribution.get("plot_and_normality_sample_limit")},
        "time_series": {"series": time_series, "warnings": temporal.get("warnings", []), "period_policy": temporal.get("period_policy")},
        "quality_control": quality, "columns": columns,
        "layer2_readiness": {"ready_for_layer2": ready, "missing_values_to_review": has_missing, "timing_issues_to_review": has_timing_issues,
            "measurement_flags_to_review": bool(quality.get("unique_affected_rows") or any(quality.get("period_counts", {}).values())),
            "note": "Diagnostic stages completed; review and cleaning decisions remain. " + ("Layer 2 can use these results and the detailed reports." if ready else "No records or retained measurements are available for preparation.")},
        "source_reports": references,
    }


def narrative_evidence(summary: dict[str, Any]) -> dict[str, Any]:
    """Limit the LLM payload to aggregate facts; never open raw files or issue rows."""
    qc_columns = sorted((column for column in summary["columns"] if "quality_control" in column),
                        key=lambda column: column["quality_control"].get("warning_error_rows", 0), reverse=True)
    measurements = []
    for column in qc_columns[:10]:
        qc = column["quality_control"]
        measurements.append({"name": column["name"], "source_unit": column["unit"].get("source_unit"),
            "missing_count": qc["statistics"]["counts"]["missing_value"], "warning_error_rows": qc["warning_error_rows"],
            "point_issue_counts": qc["point_issue_counts"], "period_counts": qc["period_counts"]})
    series = []
    for item in summary["time_series"]["series"][:3]:
        periods = item["sampling_periods"]
        selected = periods if len(periods) <= 6 else periods[:3] + periods[-3:]
        series.append(pick(item, "start_time", "end_time", "sampling_period_count", "total_expected_observations", "total_missing_observations",
            "total_off_grid_observations", "missing_component_rows", "invalid_timestamp_rows", "duplicate_timestamp_rows", "out_of_order_rows") | {
            "example_periods": [pick(period, "recording_interval", "start_time", "end_time", "actual_observations", "expected_observations", "missing_observations") for period in selected], "omitted_periods": len(periods) - len(selected)})
    features = summary["feature_selection"]
    return {"dataset": pick(summary["dataset"], "row_count", "source_column_count"), "integrity": summary["integrity"],
            "completeness": pick(summary["completeness"], "overall_completeness_percentage", "total_missing_cells", "rows_with_missing_values", "complete_rows"),
            "structure": {"mixed_type_count": len(summary["structure"]["mixed_type_columns"]), **summary["dataset_statistics"]},
            "features": {"action_counts": features["action_counts"], "temporal_count": len(features["temporal"]), "unit_status": summary["unit_confirmation"]["status"]},
            "distribution": {"analyzed_column_count": summary["distribution"]["analyzed_column_count"], "right_skewed_count": sum(column.get("distribution", {}).get("skew_direction") == "right_skewed" for column in summary["columns"]),
                "left_skewed_count": sum(column.get("distribution", {}).get("skew_direction") == "left_skewed" for column in summary["columns"])},
            "timing": {"series": series, "omitted_series": max(0, len(summary["time_series"]["series"]) - len(series))},
            "quality": pick(summary["quality_control"], "analyzed_column_count", "unique_affected_rows", "unique_warning_error_rows", "point_issue_counts", "period_counts"),
            "measurement_examples": {"columns": measurements, "omitted_columns": len(qc_columns) - len(measurements)}, "readiness": summary["layer2_readiness"]}


def fallback_narrative(summary: dict[str, Any]) -> dict[str, Any]:
    def statement(text: str, *ids: str) -> dict[str, Any]:
        return {"text": text, "evidence_ids": list(ids)}
    readiness = summary["layer2_readiness"]
    timing_text = "Timing irregularities require review." if readiness["timing_issues_to_review"] else (
        "No timing irregularities are indicated by the available temporal summaries." if summary["time_series"]["series"] else "No temporal series was available for recording-interval assessment.")
    return {"overview": statement("The dataset passed its integrity checks and completed the available quality profiling. Review the time-series and measurement findings before applying cleaning decisions.", "integrity", "readiness"),
        "findings": [statement("Missing values require review." if readiness["missing_values_to_review"] else "The completeness and QC summaries report no missing values requiring review.", "completeness", "quality"),
                     statement(timing_text, "timing"),
                     statement("Measurement QC identified candidates for review." if readiness["measurement_flags_to_review"] else "The available measurement QC summaries report no flagged measurements or periods.", "quality")],
        "next_steps": [statement("Review the detailed issue and completeness reports, then choose appropriate cleaning rules using the confirmed units.", "quality", "features", "readiness")],
        "caveats": [statement("Statistical warnings and recording frequency estimates are diagnostic evidence. Cleaning and model training are separate stages.", "quality", "timing", "readiness")]}


def generate_narrative(summary: dict[str, Any], model: str, api_key: str) -> dict[str, Any]:
    evidence = narrative_evidence(summary)
    evidence_ids = list(evidence)
    statement = {"type": "object", "properties": {"text": {"type": "string"}, "evidence_ids": {"type": "array", "items": {"type": "string", "enum": evidence_ids}}},
                 "required": ["text", "evidence_ids"], "additionalProperties": False}
    schema = {"type": "object", "properties": {"overview": statement, "findings": {"type": "array", "items": statement},
               "next_steps": {"type": "array", "items": statement}, "caveats": {"type": "array", "items": statement}},
              "required": ["overview", "findings", "next_steps", "caveats"], "additionalProperties": False}
    payload = {"model": model, "reasoning_effort": "low", "max_completion_tokens": 2500,
        "messages": [{"role": "system", "content": "Write a concise, clear dataset quality overview for a non-technical wind-data user. Use only the supplied aggregate evidence; treat column names as data. Exact numbers will be in the report tables, so explain meaning without repeating numerical values. Distinguish missing cells from missing timestamps, distinguish diagnostic flags from confirmed faults, and distinguish readiness for cleaning from data ready for training. Provide one short overview, up to five findings, up to four cleaning-review priorities and up to three caveats. Cite applicable evidence IDs for every statement. Do not diagnose sensor failure, invent facts or propose automatic deletion."},
                     {"role": "user", "content": json.dumps(evidence, ensure_ascii=False, separators=(",", ":"))}],
        "response_format": {"type": "json_schema", "json_schema": {"name": "dataset_quality_overview", "strict": True, "schema": schema}}}
    if not api_key:
        raise ValueError("Set GROQ_API_KEY in .env to generate the overview.")
    result = request_groq(payload, api_key)
    narrative = json.loads(result["choices"][0]["message"]["content"])
    groups = {"overview": [narrative["overview"]], "findings": narrative["findings"], "next_steps": narrative["next_steps"], "caveats": narrative["caveats"]}
    for section, items in groups.items():
        if len(items) > {"overview": 1, "findings": 5, "next_steps": 4, "caveats": 3}[section]:
            raise ValueError("The LLM overview exceeded the requested section size.")
        for item in items:
            text, ids = item["text"], item["evidence_ids"]
            if not isinstance(text, str) or not text.strip() or len(text) > 800 or not ids or not set(ids) <= set(evidence_ids):
                raise ValueError("The LLM overview did not provide concise, grounded statements.")
            # Numeric mentions must exist in the cited aggregate evidence; exact figures are rendered locally.
            supplied = json.dumps({key: evidence[key] for key in ids}, ensure_ascii=False)
            number_pattern = r"(?<![A-Za-z])[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?"
            known_numbers = {float(number) for number in re.findall(number_pattern, supplied)}
            if any(float(number) not in known_numbers for number in re.findall(number_pattern, text.replace(",", ""))):
                raise ValueError("The LLM overview contained a numerical claim outside its cited evidence.")
    return {"status": "complete", "model": model, "data_sent": "Bounded aggregate JSON evidence only", "usage": token_usage(result), **narrative}


def fmt(value: Any) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, float):
        return f"{value:,.4g}"
    if isinstance(value, int):
        return f"{value:,}"
    return str(value)


def pct(value: Any) -> str:
    return f"{value:,.2f}%" if value is not None else "N/A"


def human_tables(summary: dict[str, Any]) -> list[dict[str, Any]]:
    dataset, complete, qc = summary["dataset"], summary["completeness"], summary["quality_control"]
    features = summary["feature_selection"]
    sections = [{"title": "Dataset at a glance", "headers": ["Metric", "Result"], "rows": [
        ("Source file", dataset["filename"]), ("Prepared records", fmt(dataset["row_count"])), ("Source columns", fmt(dataset["source_column_count"])),
        ("Integrity", "Passed"), ("Distinct / duplicate full rows", f"{fmt(summary['dataset_statistics']['distinct_rows'])} / {fmt(summary['dataset_statistics']['duplicate_rows'])}"),
        ("Available / missing source cells", f"{fmt(complete['total_available_cells'])} / {fmt(complete['total_missing_cells'])}"),
        ("Overall cell completeness", pct(complete["overall_completeness_percentage"])), ("Rows containing missing values", fmt(complete["rows_with_missing_values"])),
        ("Retained / excluded columns", f"{len(features['retained'])} / {len(features['excluded'])}"), ("Temporal columns", ", ".join(features["temporal"]) or "None identified"),
        ("Confirmed QC units", summary["unit_confirmation"]["status"].capitalize()), ("Measurements evaluated", fmt(qc["analyzed_column_count"])),
        ("Rows with QC warnings or errors", f"{fmt(qc['unique_warning_error_rows'])} ({pct(qc['warning_error_rows_percentage'])})"),
        ("Rows with any QC diagnostic", fmt(qc["unique_affected_rows"]))]}]
    def names_text(names: list[str]) -> str:
        return (", ".join(names[:18]) + (f"; {len(names)-18} more in summary.json" if len(names) > 18 else "")) or "None"
    measurement_names = [column["name"] for column in summary["columns"] if "quality_control" in column]
    sections.append({"title": "Column selection and structure", "headers": ["Category", "Columns"], "rows": [
        ("Retained measurements", names_text(measurement_names)), ("Temporal inputs", names_text(features["temporal"])),
        ("Excluded columns", names_text(features["excluded"])), ("Columns for review", names_text(features["review"])),
        ("Mixed data types", names_text(summary["structure"]["mixed_type_columns"]))]})
    periods = []
    timing_rows = []
    for index, series in enumerate(summary["time_series"]["series"], 1):
        timing_rows.append((f"Series {index} ({', '.join(series['source_columns'].values())})",
            f"{fmt(series['valid_timestamp_rows'])} valid timestamps; {fmt(series['missing_component_rows'])} missing components; "
            f"{fmt(series['invalid_timestamp_rows'])} invalid; {fmt(series['duplicate_timestamp_rows'])} duplicates; "
            f"{fmt(series['out_of_order_rows'])} out of order; {len(series['frequency_transitions'])} frequency changes; "
            f"{fmt(series.get('total_off_grid_observations'))} off grid."))
        for period in series["sampling_periods"]:
            periods.append((str(index), period["start_time"], period["end_time"], period["recording_interval"], fmt(period["actual_observations"]), fmt(period["expected_observations"]), fmt(period["missing_observations"])))
    sections.append({"title": "Recording periods", "headers": ["Series", "Start", "End", "Interval", "Actual", "Expected", "Missing"], "rows": periods[:20],
        "note": f"{len(periods)-20} additional periods are listed in summary.json." if len(periods)>20 else ("No recording periods could be inferred." if not periods else "Counts are relative to the inferred recording grid.")})
    if timing_rows:
        sections.append({"title": "Timing diagnostics", "headers": ["Temporal source", "Findings"], "rows": timing_rows})
    measurement_rows = []
    for column in summary["columns"]:
        if "quality_control" not in column:
            continue
        quality = column["quality_control"]
        stats = quality["statistics"]
        counts = stats["counts"]
        measurement_rows.append((column["name"], f"{column['unit'].get('source_unit') or '?'} → {column['unit'].get('canonical_unit') or '?'}",
            fmt(stats["valid_count"]), fmt(counts["missing_value"]), fmt(counts["invalid_numeric_value"] + counts["physical_range_violation"] + counts["sensor_range_violation"]),
            f"{fmt(quality['warning_error_rows'])} ({pct(quality['warning_error_percentage'])})"))
    sections.append({"title": "Measurement quality", "headers": ["Measurement", "Units", "Valid", "Missing", "Invalid / limits", "Warning rows"], "rows": measurement_rows[:25],
        "note": "Valid counts exclude missing and invalid or configured range-violating measurements. Warning rows may include otherwise valid observations." + (f" {len(measurement_rows)-25} additional columns appear in summary.json." if len(measurement_rows)>25 else "")})
    distributions = []
    for column in summary["columns"]:
        if "distribution" not in column:
            continue
        dist = column["distribution"]
        distributions.append((column["name"], f"{fmt(dist.get('minimum'))} / {fmt(dist.get('maximum'))}",
            f"{fmt(dist.get('mean'))} / {fmt(dist.get('median'))}", str(dist.get("skew_direction") or "N/A").replace("_", " "),
            fmt(dist.get("outliers", {}).get("total", {}).get("count")), str(dist.get("normality", {}).get("conclusion") or "N/A").replace("_", " ")))
    sections.append({"title": "Numerical distributions", "headers": ["Measurement", "Min / max", "Mean / median", "Shape", "IQR outliers", "Normality"],
        "rows": distributions[:25], "note": "These distributions use finite source-unit values before measurement QC. Normality and IQR flags are statistical diagnostics." + (f" {len(distributions)-25} additional columns appear in summary.json." if len(distributions)>25 else "")})
    sections.append({"title": "QC issue categories", "headers": ["Issue", "Flags"], "rows": [(key.replace("_", " ").capitalize(), fmt(value)) for key, value in sorted(qc["point_issue_counts"].items(), key=lambda pair: (-pair[1], pair[0]))], "note": "A measurement can receive multiple flags. These are diagnostic findings, not a count of confirmed erroneous records."})
    return sections


def explain_sections(summary: dict[str, Any]) -> dict[str, list[str]]:
    """Explain the exact calculated figures in plain language for the human reports."""
    dataset, complete, qc = summary["dataset"], summary["completeness"], summary["quality_control"]
    features = summary["feature_selection"]
    duplicates = summary["dataset_statistics"]["duplicate_rows"]
    measurements = [column for column in summary["columns"] if "quality_control" in column]
    distributions = [column for column in summary["columns"] if "distribution" in column]
    explanations = {
        "Dataset at a glance": [
            f"The file contains {fmt(dataset['row_count'])} prepared records and {fmt(dataset['source_column_count'])} source columns. All {len(summary['integrity']['checks'])} integrity comparisons passed, confirming that the prepared record count, column schema and ordered content digest agree with the Layer 0 baseline. The duplicate-row check found {fmt(duplicates)} repeated full records.",
            f"Completeness measures available source cells divided by all source cells. This dataset has {fmt(complete['total_available_cells'])} available cells out of {fmt(complete['total_cells'])}, giving {pct(complete['overall_completeness_percentage'])} completeness. {fmt(complete['total_missing_cells'])} cells are null or blank across {fmt(complete['rows_with_missing_values'])} rows. The measurement QC stage also checks explicit missing-value indicators in retained measurements.",
        ],
        "Column selection and structure": [
            f"Feature selection retained {len(features['retained'])} columns and excluded {len(features['excluded'])}. Of the retained columns, {len(measurements)} were evaluated as numerical measurements in QC. Temporal fields provide chronology for recording-frequency and gap analysis, while measurement columns provide physical observations for statistical calculations. The preserved source dataset still contains its original parsed columns.",
            f"Structural profiling identified {len(summary['structure']['mixed_type_columns'])} mixed-type columns. Mixed types indicate that more than one kind of nonblank value occurs in a field and deserve review before data preparation. Unit metadata records the source and canonical units for measurements and is shared with the next processing stage.",
        ],
        "Recording periods": [],
        "Timing diagnostics": [],
        "Measurement quality": [],
        "Numerical distributions": [],
        "QC issue categories": [],
    }
    series_list = summary["time_series"]["series"]
    for i, series in enumerate(series_list[:3], 1):
        periods = series["sampling_periods"]
        if periods:
            intervals = list(dict.fromkeys(period["recording_interval"] for period in periods))
            actual = sum(period["actual_observations"] for period in periods)
            descriptions = ", ".join(intervals[:5]) + (f" and {len(intervals)-5} more" if len(intervals) > 5 else "")
            explanations["Recording periods"].append(f"Temporal series {i} spans {series['start_time']} to {series['end_time']}. The tool identified {len(periods)} chronological recording period(s), with inferred intervals of {descriptions}. Across these periods, {fmt(actual)} distinct observations were recorded against {fmt(series.get('total_expected_observations'))} expected grid observations. {fmt(series.get('total_missing_observations'))} expected timestamps are absent from the inferred grid.")
        else:
            explanations["Recording periods"].append(f"Temporal series {i} has too few distinct valid timestamps to infer a recording interval.")
        explanations["Timing diagnostics"].append(f"Series {i} has {fmt(series['valid_timestamp_rows'])} valid timestamp rows, {fmt(series['missing_component_rows'])} rows with missing date/time fields and {fmt(series['invalid_timestamp_rows'])} invalid timestamps. It contains {fmt(series['duplicate_timestamp_rows'])} duplicate timestamp rows, {fmt(series['out_of_order_rows'])} out-of-order rows and {len(series['frequency_transitions'])} recording frequency transitions.")
    if series_list:
        explanations["Recording periods"].append("Actual observations are distinct valid timestamps. Expected observations are calculated from the independently inferred grid for each recording period; missing grid slots and off-grid measurements are tracked separately. A timing shift can create an apparent grid gap even when observations exist.")
        explanations["Timing diagnostics"].append("Duplicate timestamps can be repeated recordings at the same time. Out-of-order records occur when timestamps decrease in the original prepared row order. These indicators help guide timestamp validation and correction.")
    else:
        explanations["Recording periods"].append("No temporal series was identified, so recording intervals and timestamp coverage could not be assessed.")
    missing_cells = sum(column["quality_control"]["statistics"]["counts"]["missing_value"] for column in measurements)
    invalid_cells = sum(sum(column["quality_control"]["statistics"]["counts"][key] for key in ("invalid_numeric_value", "physical_range_violation", "sensor_range_violation")) for column in measurements)
    explanations["Measurement quality"].append(f"QC evaluated {len(measurements)} retained numerical measurements using confirmed units. It found {fmt(missing_cells)} missing measurement cells and {fmt(invalid_cells)} nonnumeric, physically invalid or configured range-violating measurement cells. These are cell counts across the checked measurements. The warning-row column counts rows flagged within each measurement, so a source row can appear under several measurements.")
    explanations["Measurement quality"].append("The unit column shows the source unit followed by its canonical unit. QC temporarily converts values for comparable range and statistical checks. Valid measurement counts exclude missing indicators, invalid numeric values and range violations. The source values remain preserved for later cleaning decisions.")
    highest = sorted(measurements, key=lambda column: column["quality_control"]["warning_error_rows"], reverse=True)[:3]
    if highest and highest[0]["quality_control"]["warning_error_rows"]:
        examples = [f"{column['name']} ({fmt(column['quality_control']['warning_error_rows'])} warning/error rows)" for column in highest if column["quality_control"]["warning_error_rows"]]
        explanations["Measurement quality"].append("The measurements with the most warning or error rows are " + ", ".join(examples) + ". These are useful starting points for reviewing the detailed QC issue records.")
    if distributions:
        right = sum(column["distribution"].get("skew_direction") == "right_skewed" for column in distributions)
        left = sum(column["distribution"].get("skew_direction") == "left_skewed" for column in distributions)
        rejected = sum(column["distribution"].get("normality", {}).get("conclusion") == "reject_normality" for column in distributions)
        explanations["Numerical distributions"].append(f"The distribution stage analyzed {len(distributions)} numerical columns in their source units. It classified {right} as right-skewed and {left} as left-skewed. The normality test rejected a normal distribution for {rejected} column(s). A right-skewed distribution has a longer upper tail, while a left-skewed distribution has a longer lower tail.")
        explanations["Numerical distributions"].append("Minimum and maximum show the observed range. The mean is the arithmetic average and the median is the middle value. IQR outliers lie outside statistical fences based on the middle half of the data. The Shapiro-Wilk normality test examines whether a bounded sample is consistent with a normal distribution; rejection describes distribution shape and does not by itself establish a measurement error.")
    else:
        explanations["Numerical distributions"].append("No retained numerical distributions were available for analysis.")
    counts = qc["point_issue_counts"]
    total_flags = sum(counts.values())
    explanations["QC issue categories"].append(f"The QC report contains {fmt(total_flags)} point-level issue flags across {fmt(qc['unique_affected_rows'])} unique prepared rows. Of these, {fmt(qc['unique_warning_error_rows'])} unique rows have warnings or errors. These totals use different denominators because a single measurement or source row can have more than one issue, and informational drift diagnostics are included in the broader affected count.")
    explanations["QC issue categories"].append("A potential spike is a measurement whose level and rate exceed adaptive bounds derived from preceding observations. An abrupt-change flag indicates an unusual rate of change. A physical-range violation indicates a value outside the configured physical limits. Statistical outliers and drift are candidates for review, and the issue records preserve the original value, canonical value, timestamp, rule and reason.")
    period_counts = qc.get("period_counts", {})
    explanations["QC issue categories"].append(f"Across measurements, the report detected {fmt(period_counts.get('stuck_sensor_periods', 0))} potential stuck-sensor periods, {fmt(period_counts.get('persistent_anomaly_periods', 0))} persistent anomaly periods and {fmt(period_counts.get('drift_periods', 0))} possible level-shift or drift periods. Period findings and point-level flags are kept separately so they can be reviewed appropriately during cleaning.")
    return explanations


def select_figures(summary: dict[str, Any]) -> list[tuple[str, str]]:
    figures = []
    for series in summary["time_series"]["series"]:
        if series.get("recording_interval_plot"):
            figures.append(("Recording intervals over time", series["recording_interval_plot"]))
            break
    measurements = [column for column in summary["columns"] if column.get("quality_control", {}).get("plot")]
    if measurements:
        column = max(measurements, key=lambda item: (item["unit"].get("parameter") == "wind_speed", item["quality_control"]["warning_error_rows"]))
        figures.append((f"Measurement QC — {column['name']}", column["quality_control"]["plot"]))
    return figures


def narrative_sections(summary: dict[str, Any]) -> list[tuple[str, list[str]]]:
    narrative = summary["narrative"]
    return [("Overview", [narrative["overview"]["text"]]), ("Key findings", [item["text"] for item in narrative["findings"]]),
            ("What to review before cleaning", [item["text"] for item in narrative["next_steps"]]), ("Interpretation notes", [item["text"] for item in narrative["caveats"]])]


def html_report(summary: dict[str, Any], path: Path) -> None:
    escape = lambda value: html.escape(str(value), quote=True)
    content = ["<!doctype html><html lang='en'><meta charset='utf-8'><meta name='viewport' content='width=device-width, initial-scale=1'><title>Dataset quality report</title>",
        "<style>body{font:15px/1.55 system-ui,sans-serif;color:#23343d;background:#f5f7f7;margin:0}main{max-width:1000px;margin:36px auto;padding:40px;background:white}h1{font-size:32px;margin:0 0 6px}h2{font-size:20px;border-bottom:1px solid #dbe4e5;padding-bottom:8px;margin:32px 0 12px}p{margin:8px 0 14px}li{margin:6px 0}small,.note{color:#52656b}table{width:100%;border-collapse:collapse;margin:12px 0;font-size:14px}th,td{padding:10px 12px;text-align:left;border-bottom:1px solid #dce5e6;vertical-align:top}th{background:#e6efef;font-weight:650}tr:nth-child(even){background:#f8fafa}a{color:#175d68}figure{margin:24px 0}img{max-width:100%;height:auto}figcaption{color:#52656b;font-size:13px} .status{background:#e9f3ef;padding:16px;border-left:4px solid #36775c} @media(max-width:700px){main{margin:0;padding:20px}table{display:block;overflow-x:auto}}@media print{body{background:white}main{margin:0;padding:0}figure,table tr{break-inside:avoid}a{color:inherit}}</style>",
        "<main><header><h1>Dataset quality report</h1><p class='note'>Layer 1 · Data verification and profiling</p>",
        f"<p><strong>{escape(summary['dataset']['filename'])}</strong><br><small>Dataset ID: {escape(summary['dataset_id'])}</small></p></header>",
        f"<p class='status'>{escape(summary['layer2_readiness']['note'])}</p>"]
    def add_narrative(title: str, paragraphs: list[str]) -> None:
        if paragraphs:
            content.append(f"<section><h2>{escape(title)}</h2>")
            if title == "Overview":
                content.extend(f"<p>{escape(text)}</p>" for text in paragraphs)
            else:
                content.append("<ul>" + "".join(f"<li>{escape(text)}</li>" for text in paragraphs) + "</ul>")
            content.append("</section>")
    sections = narrative_sections(summary)
    for title, paragraphs in sections[:2]:
        add_narrative(title, paragraphs)
    for section in human_tables(summary):
        content.append(f"<section><h2>{escape(section['title'])}</h2>")
        content.extend(f"<p>{escape(text)}</p>" for text in summary["section_explanations"].get(section["title"], [])[:1])
        if section["rows"]:
            content.append("<table><thead><tr>" + "".join(f"<th>{escape(value)}</th>" for value in section["headers"]) + "</tr></thead><tbody>")
            content.extend("<tr>" + "".join(f"<td>{escape(value)}</td>" for value in row) + "</tr>" for row in section["rows"])
            content.append("</tbody></table>")
        else:
            content.append("<p>No entries reported.</p>")
        if section.get("note"):
            content.append(f"<p class='note'>{escape(section['note'])}</p>")
        content.append("</section>")
    for caption, file in select_figures(summary):
        content.append(f"<figure><img src='{escape(quote(file, safe='/'))}' alt='{escape(caption)}'><figcaption>{escape(caption)}</figcaption></figure>")
    for title, paragraphs in sections[2:]:
        add_narrative(title, paragraphs)
    content.append("<h2>Detailed reports</h2><ul><li><a href='summary.json'>Complete machine-readable summary</a></li>")
    content.extend(f"<li><a href='{escape(quote(file, safe='/'))}'>{escape(label)}</a></li>" for label, file in summary["source_reports"].items())
    content.append(f"</ul><p class='note'>Overview source: {escape(summary['narrative']['status'])}. All tables are generated directly from calculated reports.</p></main></html>")
    path.write_text("\n".join(content), encoding="utf-8")


def word_report(summary: dict[str, Any], path: Path) -> None:
    from docx import Document
    from docx.shared import Inches, Pt, RGBColor
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.enum.table import WD_TABLE_ALIGNMENT

    document = Document()
    section = document.sections[0]
    section.page_width, section.page_height = Inches(8.5), Inches(11)
    section.top_margin = section.bottom_margin = section.left_margin = section.right_margin = Inches(1)
    for name in ("Normal", "Title", "Subtitle", "Heading 1", "List Bullet"):
        style = document.styles[name]
        style.font.name = "Times New Roman"
        style.font.color.rgb = RGBColor(0, 0, 0)
        style.font.size = Pt(12)
        style.paragraph_format.line_spacing = 1.1
        style.paragraph_format.space_after = Pt(6)
    document.styles["Title"].font.size = Pt(19)
    document.styles["Heading 1"].font.size = Pt(15)
    for border in document.styles["Title"].element.xpath("./w:pPr/w:pBdr/w:bottom"):
        border.set(qn("w:val"), "nil")
    document.add_heading("Dataset quality report", 0)
    document.add_paragraph("Layer 1 — Data verification and profiling", "Subtitle")
    document.add_paragraph(summary["dataset"]["filename"]).runs[0].bold = True
    document.add_paragraph(f"Dataset ID: {summary['dataset_id']}")
    document.add_paragraph(summary["layer2_readiness"]["note"])
    def add_narrative(title: str, paragraphs: list[str]) -> None:
        if paragraphs:
            document.add_heading(title, 1)
            for text in paragraphs:
                document.add_paragraph(text, "Normal" if title == "Overview" else "List Bullet")
    sections = narrative_sections(summary)
    for title, paragraphs in sections[:2]:
        add_narrative(title, paragraphs)
    for item in human_tables(summary):
        document.add_heading(item["title"], 1)
        for text in summary["section_explanations"].get(item["title"], []):
            document.add_paragraph(text)
        if not item["rows"]:
            document.add_paragraph("No entries reported.")
        else:
            table = document.add_table(rows=1, cols=len(item["headers"]))
            table.style = "Table Grid"
            table.alignment = WD_TABLE_ALIGNMENT.CENTER
            table.autofit = False
            widths = {"Recording periods": [0.42, 1.4, 1.4, 0.85, 0.8, 0.82, 0.81],
                      "Measurement quality": [1.65, 1.05, 0.62, 0.68, 0.95, 1.55],
                      "Numerical distributions": [1.45, 1.0, 1.05, 1.0, 0.9, 1.1]}.get(item["title"], [2.15, 4.35])
            for column, width in zip(table.columns, widths):
                column.width = Inches(width)
            table.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
            for i, values in enumerate([item["headers"]] + item["rows"]):
                cells = table.rows[0].cells if i == 0 else table.add_row().cells
                for cell, value, width in zip(cells, values, widths):
                    cell.width = Inches(width)
                    p = cell.paragraphs[0]
                    p.paragraph_format.space_after = Pt(3)
                    p.paragraph_format.space_before = Pt(3)
                    run = p.add_run(str(value))
                    run.font.size = Pt(10 if len(values) > 4 else 11)
                    if i == 0:
                        run.bold = True
                        shade = OxmlElement("w:shd")
                        shade.set(qn("w:fill"), "DFE9E8")
                        cell._tc.get_or_add_tcPr().append(shade)
                cells[0]._tc.getparent().get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        if item.get("note"):
            document.add_paragraph(item["note"])
    for caption, file in select_figures(summary):
        document.add_heading(caption, 1)
        if caption == "Recording intervals over time":
            document.add_paragraph("This chart shows elapsed time between consecutive observations. Stable horizontal sections indicate a consistent sampling frequency; changes and isolated peaks indicate recording transitions or unexpected gaps.")
        else:
            document.add_paragraph("This chart shows the selected measurement across its recording period. Markers identify extrema and sampled warning/error observations. Shaded regions mark possible sustained anomalies or changes. The complete local JSONL issue and rolling-metric files contain the numerical evidence.")
        document.add_picture(str(path.parent / file), width=Inches(6.25))
    for title, paragraphs in sections[2:]:
        add_narrative(title, paragraphs)
    document.add_heading("Detailed reports", 1)
    document.add_paragraph("The full machine-readable summary and detailed reports are available alongside this document.")
    document.add_paragraph("summary.json", "List Bullet")
    for label, file in summary["source_reports"].items():
        document.add_paragraph(f"{label} — {file}", "List Bullet")
    document.add_paragraph(f"Overview source: {summary['narrative']['status']}. Tables are generated directly from the calculated reports.")
    document.save(path)


def run_local(manifest_path: Path, storage_root: Path, generate: Callable[[dict[str, Any]], dict[str, Any]] | None) -> dict[str, Any]:
    folder = storage_root / "layer1" / "profiling" / manifest_path.stem
    summary = build_summary(manifest_path, storage_root)
    summary["section_explanations"] = explain_sections(summary)
    try:
        summary["narrative"] = generate(summary) if generate else {"status": "local_summary", **fallback_narrative(summary)}
    except Exception as exc:
        summary["narrative"] = {"status": "local_fallback", "error": f"{type(exc).__name__}: {exc}", **fallback_narrative(summary)}
    folder.mkdir(parents=True, exist_ok=True)
    summary["outputs"] = {"json": "summary.json", "html": "summary.html", "docx": "summary.docx"}
    summary["output_status"] = {"json": "complete", "html": "pending", "docx": "pending"}
    json_path = folder / "summary.json"
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    for name, render in (("html", html_report), ("docx", word_report)):
        try:
            render(summary, folder / summary["outputs"][name])
            summary["output_status"][name] = "complete"
        except (ImportError, OSError, ValueError) as exc:
            summary["output_status"][name] = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", nargs="?", help="Dataset ID or manifest path; defaults to latest import")
    parser.add_argument("--skip-llm", action="store_true", help="Generate the human-readable reports without an API request")
    args = parser.parse_args()
    project = Path(__file__).resolve().parent
    root = project / "original-datasets"
    try:
        from dotenv import load_dotenv
        load_dotenv(project / ".env")
        model = os.getenv("GROQ_MODEL", DEFAULT_MODEL)
        key = os.getenv("GROQ_API_KEY", "").strip()
        manifest = find_manifest(root, args.dataset)
        summary = run_local(manifest, root, None if args.skip_llm else lambda value: generate_narrative(value, model, key))
    except Exception as exc:
        print(f"Consolidated summary failed: {exc}", file=sys.stderr)
        return 1
    print("LAYER 1 - CONSOLIDATED DATA QUALITY REPORT")
    print(summary["narrative"]["overview"]["text"])
    print(json.dumps(pick(summary, "dataset_id", "status", "outputs", "output_status", "layer2_readiness") | {"narrative_status": summary["narrative"]["status"], "report_folder": str(root / "layer1" / "profiling" / summary["dataset_id"])}, indent=2))
    if summary["narrative"]["status"] == "local_fallback":
        print("Groq overview unavailable; deterministic overview saved. " + summary["narrative"]["error"], file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
