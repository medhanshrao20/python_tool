"""Layer 1: verify prepared Parquet and profile its structure, completeness and statistics."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from layer0_loading import require, update_record_digest


# Local-file related code: locate the Layer 0 manifest by dataset ID or path.
def find_manifest(storage_root: Path, dataset: str | None) -> Path:
    manifest_dir = storage_root / "layer0" / "manifests"
    legacy_dir = storage_root / "manifests"
    if dataset:
        candidate = Path(dataset)
        if candidate.suffix.lower() != ".json":
            candidate = manifest_dir / f"{dataset}.json"
        elif candidate.parent == Path("."):
            candidate = manifest_dir / candidate
        if not candidate.is_file() and candidate.parent == manifest_dir:
            candidate = legacy_dir / candidate.name
        if not candidate.is_file():
            raise FileNotFoundError(candidate)
        return candidate.resolve()

    manifests = sorted(
        [*manifest_dir.glob("*.json"), *legacy_dir.glob("*.json")],
        key=lambda path: path.stat().st_mtime_ns, reverse=True,
    )
    if not manifests:
        raise FileNotFoundError("No Layer 0 manifest found. Run layer0_loading.py first.")
    return manifests[0].resolve()


# Local-file related code: resolve a prepared file inside this project's storage.
def prepared_file(storage_root: Path, manifest: dict[str, Any]) -> Path:
    objects = manifest["parquet_objects"]
    if len(objects) != 1:
        raise ValueError("Expected one prepared Parquet file from Layer 0.")
    path = (storage_root / objects[0]).resolve()
    prepared_roots = (storage_root / "layer0" / "prepared", storage_root / "prepared")
    if not any(path.is_relative_to(root.resolve()) for root in prepared_roots):
        raise ValueError("Manifest points outside the prepared datasets folder.")
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def calculate_baseline(parquet_path: Path, batch_size: int) -> dict[str, Any]:
    """Read actual Parquet records through DuckDB and independently hash them."""
    duckdb = require("duckdb")
    digest = hashlib.sha256()
    record_count = 0
    with duckdb.connect() as connection:
        # Preserve the original record order in the single Layer 0 Parquet file.
        connection.execute("SET preserve_insertion_order = true")
        cursor = connection.execute("SELECT * FROM read_parquet(?)", [str(parquet_path)])
        column_names = [column[0] for column in cursor.description]
        column_types = [str(column[1]) for column in cursor.description]
        while batch := cursor.fetchmany(batch_size):
            for row in batch:
                update_record_digest(digest, row)
            record_count += len(batch)

    return {
        "record_count": record_count,
        "column_count": len(column_names),
        "column_names": column_names,
        "column_types": column_types,
        "records_sha256": digest.hexdigest(),
    }


def compare_baselines(expected: dict[str, Any], actual: dict[str, Any]) -> dict[str, Any]:
    return {
        name: {"layer0": expected[name], "layer1": value,
               "status": "PASS" if expected[name] == value else "FAIL"}
        for name, value in actual.items()
    }


# Local-file related code: compare the manifest baseline and save the verification report.
def run_local(manifest_path: Path, storage_root: Path, batch_size: int) -> dict[str, Any]:
    report = {
        "dataset_id": manifest_path.stem,
        "verified_utc": datetime.now(timezone.utc).isoformat(),
        "layer0_manifest": str(manifest_path),
        "status": "failed",
        "ready_for_profiling": False,
    }
    report_path = storage_root / "layer1" / "integrity" / f"{manifest_path.stem}.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["dataset_id"] != manifest_path.stem:
            raise ValueError("Manifest filename does not match its dataset ID.")
        if manifest["status"] != "complete":
            raise ValueError("Layer 0 import is incomplete. Verification cannot proceed.")
        baseline = manifest.get("integrity_baseline")
        if not baseline or baseline.get("version") != 1:
            raise ValueError("Layer 0 integrity baseline is missing or unsupported. Re-import the original dataset using the updated Layer 0 loader.")
        parquet_path = prepared_file(storage_root, manifest)
        report["parquet_file"] = str(parquet_path)
        actual = calculate_baseline(parquet_path, batch_size)
        report["comparisons"] = compare_baselines(baseline, actual)
        passed = all(check["status"] == "PASS" for check in report["comparisons"].values())
        report["status"] = "passed" if passed else "failed"
        report["ready_for_profiling"] = passed
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"

    report["report_path"] = str(report_path)
    try:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        # Local-file related code: create the profiling output folder.
        (storage_root / "layer1" / "profiling").mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError as exc:
        report["status"] = "failed"
        report["ready_for_profiling"] = False
        report["report_error"] = str(exc)
    return report


def quote_identifier(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def percentage(count: int, total: int) -> float | None:
    return round(count / total * 100, 6) if total else None


FINITE_NUMBER_PATTERN = r"[+-]?([0-9]+(\.[0-9]*)?|\.[0-9]+)([eE][+-]?[0-9]+)?"


def infer_column_role(name: str, inferred_type: str) -> str:
    """Suggest a role from the column name and observed type."""
    if name == "_raw_record_json":
        return "internal_metadata"
    normalized_name = name.lower().replace(" ", "_")
    if normalized_name in {"id", "identifier"} or normalized_name.endswith("_id"):
        return "identifier_candidate"
    if temporal_hint(name, inferred_type) != "none":
        return "temporal_candidate"
    if inferred_type == "DOUBLE":
        return "measurement_candidate"
    if inferred_type == "BOOLEAN":
        return "boolean_flag_candidate"
    if inferred_type == "TEXT":
        return "text_or_category_candidate"
    return "undetermined"


def temporal_hint(name: str, inferred_type: str) -> str:
    """Identify obvious temporal fields, including numeric hour components."""
    normalized = "_".join(name.lower().split("(", 1)[0].replace("/", " ").replace("-", " ").replace("_", " ").split())
    if inferred_type == "TIMESTAMP" or normalized in {"datetime", "date_time", "timestamp", "time_stamp"} or normalized.endswith(("_timestamp", "_datetime")):
        return "timestamp"
    if inferred_type == "DATE" or normalized == "date" or normalized.endswith("_date"):
        return "date"
    if normalized in {"hour", "hours", "hr", "hrs", "hour_of_day"}:
        return "hour"
    if normalized in {"minute", "minutes", "min", "minute_of_hour"}:
        return "minute"
    if normalized in {"jul", "julian_day", "day_of_year", "doy"}:
        return "day_of_year"
    if normalized == "time" or normalized.endswith("_time"):
        return "time"
    return "none"


def profile_structure(parquet_path: Path) -> dict[str, Any]:
    """Inspect every stored column using DuckDB without changing the Parquet file."""
    duckdb = require("duckdb")
    columns = []
    with duckdb.connect() as connection:
        schema = connection.execute("SELECT * FROM read_parquet(?) LIMIT 0", [str(parquet_path)]).description
        row_count = connection.execute("SELECT COUNT(*) FROM read_parquet(?)", [str(parquet_path)]).fetchone()[0]
        for name, stored_type, *_ in schema:
            identifier = quote_identifier(name)
            # Blank and null cells do not determine the inferred column type.
            # All numeric values use DOUBLE (64-bit floating point), including whole numbers.
            type_expression = rf"""
                CASE
                    WHEN value IS NULL THEN 'NULL'
                    WHEN value = '' THEN 'EMPTY'
                    WHEN lower(value) IN ('true', 'false') THEN 'BOOLEAN'
                    WHEN regexp_full_match(value, '{FINITE_NUMBER_PATTERN}')
                         AND isfinite(TRY_CAST(value AS DOUBLE)) THEN 'DOUBLE'
                    WHEN regexp_full_match(value, '[0-9]{{4}}-[0-9]{{2}}-[0-9]{{2}}')
                         AND TRY_CAST(value AS DATE) IS NOT NULL THEN 'DATE'
                    WHEN try_strptime(value, ['%d/%m/%Y', '%d-%m-%Y', '%d.%m.%Y', '%m/%d/%Y', '%m-%d-%Y', '%m.%d.%Y', '%Y/%m/%d']) IS NOT NULL THEN 'DATE'
                    WHEN regexp_matches(value, '^[0-9]{{4}}-[0-9]{{2}}-[0-9]{{2}}[T ][0-9]{{2}}:[0-9]{{2}}')
                         AND TRY_CAST(value AS TIMESTAMPTZ) IS NOT NULL THEN 'TIMESTAMP'
                    WHEN try_strptime(value, ['%d/%m/%Y %H:%M', '%d/%m/%Y %H:%M:%S', '%d/%m/%Y %H:%M:%S.%f',
                         '%d-%m-%Y %H:%M', '%d-%m-%Y %H:%M:%S', '%d.%m.%Y %H:%M', '%d.%m.%Y %H:%M:%S',
                         '%m/%d/%Y %H:%M', '%m/%d/%Y %H:%M:%S', '%m/%d/%Y %H:%M:%S.%f',
                         '%m-%d-%Y %H:%M', '%m-%d-%Y %H:%M:%S', '%m.%d.%Y %H:%M', '%m.%d.%Y %H:%M:%S',
                         '%Y/%m/%d %H:%M', '%Y/%m/%d %H:%M:%S']) IS NOT NULL THEN 'TIMESTAMP'
                    WHEN (starts_with(value, '{{') OR starts_with(value, '['))
                         AND json_valid(value) THEN 'JSON'
                    ELSE 'TEXT'
                END
            """
            counts = dict(connection.execute(f"""
                SELECT {type_expression} AS detected_type, COUNT(*)
                FROM (SELECT trim(CAST({identifier} AS VARCHAR)) AS value FROM read_parquet(?))
                GROUP BY detected_type ORDER BY detected_type
            """, [str(parquet_path)]).fetchall())
            detected = {kind: count for kind, count in counts.items() if kind not in {"NULL", "EMPTY"}}
            mixed = len(detected) > 1
            inferred_type = "MIXED" if mixed else next(iter(detected), "UNKNOWN")
            empty_count = counts.get("EMPTY", 0)
            columns.append({
                "name": name,
                "stored_type": str(stored_type),
                "inferred_type": inferred_type,
                "mixed_types": mixed,
                "detected_type_counts": detected,
                "total_rows": row_count,
                "null_count": counts.get("NULL", 0),
                "empty_count": empty_count,
                "empty_percentage": percentage(empty_count, row_count),
                "suggested_role": infer_column_role(name, inferred_type),
                "internal_column": name == "_raw_record_json",
            })
    return {
        "row_count": row_count,
        "column_count": len(columns),
        "source_column_count": sum(not column["internal_column"] for column in columns),
        "column_names": [column["name"] for column in columns],
        "mixed_type_columns": [column["name"] for column in columns if column["mixed_types"]],
        "numeric_type_policy": "DOUBLE (64-bit floating point) for all finite numeric values",
        "columns": columns,
    }


# Local-file related code: save structural profiling results after verification passes.
def run_structural_profiling(integrity_report: dict[str, Any], storage_root: Path) -> dict[str, Any]:
    dataset_id = integrity_report["dataset_id"]
    report_path = storage_root / "layer1" / "profiling" / dataset_id / "structural.json"
    report = {
        "dataset_id": dataset_id,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "integrity_report": integrity_report["report_path"],
        "parquet_file": integrity_report["parquet_file"],
        "status": "failed",
        "report_path": str(report_path),
    }
    try:
        report.update(profile_structure(Path(report["parquet_file"])))
        report["status"] = "complete"
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    try:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError as exc:
        report["status"] = "failed"
        report["report_error"] = str(exc)
    return report


def profile_completeness(structural_report: dict[str, Any]) -> dict[str, Any]:
    """Summarize missing cells and affected rows across prepared source columns."""
    duckdb = require("duckdb")
    row_count = structural_report["row_count"]
    source_columns = [column for column in structural_report["columns"] if not column["internal_column"]]
    columns = []
    completely_empty_columns = []
    for column in source_columns:
        null_count = column["null_count"]
        empty_count = column["empty_count"]
        missing_count = null_count + empty_count
        available_count = row_count - missing_count
        columns.append({
            "name": column["name"],
            "total_rows": row_count,
            "null_count": null_count,
            "null_percentage": percentage(null_count, row_count),
            "empty_count": empty_count,
            "empty_percentage": percentage(empty_count, row_count),
            "missing_count": missing_count,
            "missing_percentage": percentage(missing_count, row_count),
            "available_count": available_count,
            "available_percentage": percentage(available_count, row_count),
        })
        if row_count and missing_count == row_count:
            completely_empty_columns.append(column["name"])

    # Use the same blank-value rule as structural profiling. A missing cell is
    # either SQL NULL or a string that is empty after DuckDB trim().
    missing_conditions = []
    for column in source_columns:
        identifier = quote_identifier(column["name"])
        missing_conditions.append(f"({identifier} IS NULL OR trim(CAST({identifier} AS VARCHAR)) = '')")

    rows_with_missing = 0
    rows_entirely_missing = 0
    if missing_conditions:
        with duckdb.connect() as connection:
            actual_rows, rows_with_missing, rows_entirely_missing = connection.execute(f"""
                SELECT COUNT(*),
                       COUNT(*) FILTER (WHERE {' OR '.join(missing_conditions)}),
                       COUNT(*) FILTER (WHERE {' AND '.join(missing_conditions)})
                FROM read_parquet(?)
            """, [structural_report["parquet_file"]]).fetchone()
        if actual_rows != row_count:
            raise RuntimeError("Parquet row count changed after structural profiling.")

    total_cells = row_count * len(columns)
    total_null = sum(column["null_count"] for column in columns)
    total_empty = sum(column["empty_count"] for column in columns)
    total_missing = total_null + total_empty
    total_available = total_cells - total_missing
    return {
        "row_count": row_count,
        "source_column_count": len(columns),
        "total_cells": total_cells,
        "total_null_cells": total_null,
        "total_empty_cells": total_empty,
        "total_missing_cells": total_missing,
        "overall_missing_percentage": percentage(total_missing, total_cells),
        "total_available_cells": total_available,
        "overall_completeness_percentage": percentage(total_available, total_cells),
        "rows_with_missing_values": rows_with_missing,
        "rows_with_missing_percentage": percentage(rows_with_missing, row_count),
        "rows_entirely_missing": rows_entirely_missing,
        "complete_rows": row_count - rows_with_missing,
        "complete_rows_percentage": percentage(row_count - rows_with_missing, row_count),
        "completely_empty_columns": completely_empty_columns,
        "columns": columns,
    }


# Local-file related code: save completeness profiling results after structure profiling.
def run_completeness_profiling(structural_report: dict[str, Any], storage_root: Path) -> dict[str, Any]:
    dataset_id = structural_report["dataset_id"]
    report_path = storage_root / "layer1" / "profiling" / dataset_id / "completeness.json"
    report = {
        "dataset_id": dataset_id,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "structural_report": structural_report["report_path"],
        "parquet_file": structural_report["parquet_file"],
        "status": "failed",
        "report_path": str(report_path),
    }
    try:
        report.update(profile_completeness(structural_report))
        report["status"] = "complete"
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    try:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError as exc:
        report["status"] = "failed"
        report["report_error"] = str(exc)
    return report


def profile_statistics(structural_report: dict[str, Any]) -> dict[str, Any]:
    """Count distinct full rows and calculate statistics on numeric measurements."""
    duckdb = require("duckdb")
    parquet_file = structural_report["parquet_file"]
    source_columns = [column for column in structural_report["columns"] if not column["internal_column"]]
    numerical_columns = []

    with duckdb.connect() as connection:
        total_rows = connection.execute("SELECT COUNT(*) FROM read_parquet(?)", [parquet_file]).fetchone()[0]
        if total_rows != structural_report["row_count"]:
            raise RuntimeError("Parquet row count changed after structural profiling.")

        if source_columns:
            identifiers = ", ".join(quote_identifier(column["name"]) for column in source_columns)
            distinct_rows = connection.execute(f"""
                SELECT COUNT(*) FROM (SELECT DISTINCT {identifiers} FROM read_parquet(?))
            """, [parquet_file]).fetchone()[0]
        else:
            distinct_rows = int(total_rows > 0)

        for column in source_columns:
            detected_types = set(column["detected_type_counts"])
            if column["suggested_role"] in {"identifier_candidate", "temporal_candidate"}:
                continue
            if "DOUBLE" not in detected_types or not detected_types <= {"DOUBLE", "TEXT"}:
                continue
            identifier = quote_identifier(column["name"])
            # The same finite-number rule used for structural profiling excludes
            # blanks, nulls and nonnumeric text in mixed measurement columns.
            cursor = connection.execute(f"""
                WITH source_values AS (
                    SELECT trim(CAST({identifier} AS VARCHAR)) AS value FROM read_parquet(?)
                ), numeric_values AS (
                    SELECT CASE WHEN regexp_full_match(value, ?) AND isfinite(TRY_CAST(value AS DOUBLE))
                                THEN TRY_CAST(value AS DOUBLE) END AS number
                    FROM source_values
                )
                SELECT COUNT(number) AS valid_numeric_count,
                       MIN(number) AS minimum, MAX(number) AS maximum,
                       AVG(number) AS mean, MEDIAN(number) AS median,
                       STDDEV_POP(number) AS standard_deviation, VAR_POP(number) AS variance
                FROM numeric_values
            """, [parquet_file, FINITE_NUMBER_PATTERN])
            statistics = dict(zip((field[0] for field in cursor.description), cursor.fetchone()))
            if statistics["valid_numeric_count"] != column["detected_type_counts"]["DOUBLE"]:
                raise RuntimeError(f"Numeric value count changed after structural profiling: {column['name']}")
            for key, value in statistics.items():
                if isinstance(value, float) and not math.isfinite(value):
                    statistics[key] = None
            numerical_columns.append({"name": column["name"], **statistics})

    return {
        "dataset_statistics": {
            "total_rows": total_rows,
            "distinct_rows": distinct_rows,
            "duplicate_rows": total_rows - distinct_rows,
        },
        "numerical_statistics_method": "Population standard deviation and variance; finite DOUBLE values only",
        "numerical_columns": numerical_columns,
    }


# Local-file related code: save combined row uniqueness and numerical statistics.
def run_statistical_profiling(structural_report: dict[str, Any], storage_root: Path) -> dict[str, Any]:
    dataset_id = structural_report["dataset_id"]
    report_path = storage_root / "layer1" / "profiling" / dataset_id / "statistical.json"
    report = {
        "dataset_id": dataset_id,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "structural_report": structural_report["report_path"],
        "parquet_file": structural_report["parquet_file"],
        "status": "failed",
        "report_path": str(report_path),
    }
    try:
        report.update(profile_statistics(structural_report))
        report["status"] = "complete"
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    try:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError as exc:
        report["status"] = "failed"
        report["report_error"] = str(exc)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", nargs="?", help="Layer 0 dataset ID or manifest path (default: latest import)")
    parser.add_argument("--batch-size", type=int, default=50_000)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    storage_root = Path(__file__).resolve().parent / "original-datasets"
    try:
        manifest_path = find_manifest(storage_root, args.dataset)
        report = run_local(manifest_path, storage_root, args.batch_size)
    except Exception as exc:
        print(f"LAYER 1 INTEGRITY VERIFICATION FAILED: {exc}", file=sys.stderr)
        return 1

    print("LAYER 1 - INTEGRITY VERIFICATION")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report["ready_for_profiling"]:
        print("Verification passed. Starting structural profiling.")
        structural_report = run_structural_profiling(report, storage_root)
        print("LAYER 1 - STRUCTURAL PROFILING")
        print(json.dumps(structural_report, ensure_ascii=False, indent=2))
        if structural_report["status"] != "complete":
            return 1
        from unit_metadata import metadata_path, update_profile_metadata
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            unit_report = update_profile_metadata(storage_root, structural_report, manifest)
            print("LAYER 1 - UNIT METADATA")
            print(json.dumps({**unit_report, "metadata_path": str(metadata_path(storage_root, manifest_path.stem))}, ensure_ascii=False, indent=2))
        except Exception as exc:
            print(f"Unit metadata validation failed: {exc}", file=sys.stderr)
            return 1
        completeness_report = run_completeness_profiling(structural_report, storage_root)
        print("LAYER 1 - COMPLETENESS PROFILING")
        print(json.dumps(completeness_report, ensure_ascii=False, indent=2))
        if completeness_report["status"] != "complete":
            return 1
        statistical_report = run_statistical_profiling(structural_report, storage_root)
        print("LAYER 1 - STATISTICAL PROFILING")
        print(json.dumps(statistical_report, ensure_ascii=False, indent=2))
        return 0 if statistical_report["status"] == "complete" else 1
    print("Verification failed. Profiling is blocked.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
