"""Analyze retained measurements and validate temporal inputs locally."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from layer1 import FINITE_NUMBER_PATTERN, find_manifest, percentage, prepared_file, quote_identifier, temporal_hint
from layer1_llm import DEFAULT_MODEL, interpret_time_series, load_profile
from layer1_time_series import profile_time_series


SAMPLE_LIMIT = 5000
SIGNIFICANCE_LEVEL = 0.05


def finite_or_none(value: Any) -> Any:
    return None if isinstance(value, float) and not math.isfinite(value) else value


def counts_with_percentages(counts: dict[str, int], total: int) -> dict[str, Any]:
    return {name: {"count": count, "percentage": percentage(count, total)} for name, count in counts.items()}


def normality_test(values: Any, total: int) -> dict[str, Any]:
    import numpy as np
    from scipy import stats

    count = len(values)
    report = {
        "test": "Shapiro-Wilk",
        "significance_level": SIGNIFICANCE_LEVEL,
        "sample_size": count,
        "total_valid_values": total,
        "sampled": count < total,
        "statistic": None,
        "p_value": None,
        "conclusion": "not_applicable",
    }
    if count < 3 or np.min(values) == np.max(values):
        report["reason"] = "Normality testing requires at least three nonconstant values."
        return report
    statistic, p_value = stats.shapiro(values)
    report["statistic"] = finite_or_none(float(statistic))
    report["p_value"] = finite_or_none(float(p_value))
    if report["p_value"] is not None:
        report["conclusion"] = "reject_normality" if p_value < SIGNIFICANCE_LEVEL else "normality_not_rejected"
    return report


def skew_direction(value: float | None, minimum: float, maximum: float) -> str:
    if minimum == maximum:
        return "constant"
    if value is None:
        return "undetermined"
    if value > 0.5:
        return "right_skewed"
    if value < -0.5:
        return "left_skewed"
    return "approximately_symmetric"


def distribution_statistics(connection: Any, parquet_path: Path, name: str, total_rows: int) -> tuple[dict[str, Any], list[float]]:
    identifier = quote_identifier(name)
    numeric_cte = f"""
        WITH source_values AS (
            SELECT trim(CAST({identifier} AS VARCHAR)) AS value FROM read_parquet(?)
        ), numeric_values AS (
            SELECT TRY_CAST(value AS DOUBLE) AS number FROM source_values
            WHERE regexp_full_match(value, ?) AND isfinite(TRY_CAST(value AS DOUBLE))
        )
    """
    parameters = [str(parquet_path), FINITE_NUMBER_PATTERN]
    cursor = connection.execute(numeric_cte + """
        SELECT COUNT(*) AS valid_count, MIN(number) AS minimum, MAX(number) AS maximum,
               AVG(number) AS mean, MEDIAN(number) AS median,
               quantile_cont(number, [0.05, 0.25, 0.5, 0.75, 0.95]) AS quantiles,
               CASE WHEN COUNT(*) >= 3 AND MIN(number) <> MAX(number) THEN skewness(number) END AS skewness,
               CASE WHEN COUNT(*) >= 4 AND MIN(number) <> MAX(number) THEN kurtosis(number) END AS kurtosis
        FROM numeric_values
    """, parameters)
    values = dict(zip((field[0] for field in cursor.description), cursor.fetchone()))
    count = values["valid_count"]
    report = {"name": name, "total_rows": total_rows, "valid_numeric_count": count,
              "excluded_value_count": total_rows - count, "status": "complete"}
    if not count:
        report["status"] = "no_valid_numeric_values"
        return report, []

    mean, median = values["mean"], values["median"]
    minimum, maximum = values["minimum"], values["maximum"]
    p05, q1, p50, q3, p95 = values["quantiles"]
    iqr = q3 - q1
    lower_fence, upper_fence = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    below_mean, equal_mean, above_mean, below_median, equal_median, above_median, low, high, lower_whisker, upper_whisker = connection.execute(numeric_cte + """
        SELECT COUNT(*) FILTER (WHERE number < ?), COUNT(*) FILTER (WHERE number = ?), COUNT(*) FILTER (WHERE number > ?),
               COUNT(*) FILTER (WHERE number < ?), COUNT(*) FILTER (WHERE number = ?), COUNT(*) FILTER (WHERE number > ?),
               COUNT(*) FILTER (WHERE number < ?), COUNT(*) FILTER (WHERE number > ?),
               MIN(number) FILTER (WHERE number >= ?), MAX(number) FILTER (WHERE number <= ?)
        FROM numeric_values
    """, parameters + [mean, mean, mean, median, median, median, lower_fence, upper_fence, lower_fence, upper_fence]).fetchone()

    sample = [row[0] for row in connection.execute(numeric_cte + f"""
        SELECT number FROM numeric_values USING SAMPLE reservoir({SAMPLE_LIMIT} ROWS) REPEATABLE (42)
    """, parameters).fetchall()]
    skewness = finite_or_none(values["skewness"])
    report.update({
        "minimum": minimum, "maximum": maximum, "mean": finite_or_none(mean), "median": median,
        "range": finite_or_none(maximum - minimum),
        "quantiles": {"p05": p05, "p25": q1, "p50": p50, "p75": q3, "p95": p95},
        "interquartile_range": finite_or_none(iqr),
        "around_mean": counts_with_percentages({"below": below_mean, "equal": equal_mean, "above": above_mean}, count),
        "around_median": counts_with_percentages({"below": below_median, "equal": equal_median, "above": above_median}, count),
        "skewness": skewness,
        "skew_direction": skew_direction(skewness, minimum, maximum),
        "kurtosis": finite_or_none(values["kurtosis"]),
        "kurtosis_definition": "Bias-corrected excess kurtosis; normal distribution reference is zero",
        "outliers": {
            "method": "1.5 x IQR fences",
            "lower_fence": finite_or_none(lower_fence), "upper_fence": finite_or_none(upper_fence),
            "lower_whisker": lower_whisker, "upper_whisker": upper_whisker,
            **counts_with_percentages({"below_lower_fence": low, "above_upper_fence": high, "total": low + high}, count),
        },
        "normality": normality_test(sample, count),
    })
    return report, sample


def plot_directory(root: Path, name: str) -> Path:
    safe_name = re.sub(r"[^A-Za-z0-9_-]", "_", name).strip("_-")[:40] or "column"
    suffix = hashlib.sha256(name.encode("utf-8")).hexdigest()[:10]
    return root / f"{safe_name}_{suffix}"


def create_plots(report: dict[str, Any], sample: list[float], folder: Path) -> dict[str, str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from scipy import stats

    folder.mkdir(parents=True, exist_ok=True)
    values = np.asarray(sample, dtype=float)
    name = report["name"]
    sample_label = f"Plot sample: {len(values):,} of {report['valid_numeric_count']:,} valid values"
    plots = {}

    def save(fig: Any, filename: str) -> None:
        path = folder / filename
        try:
            fig.tight_layout()
            fig.savefig(path, dpi=150, bbox_inches="tight")
            plots[filename.removesuffix(".png")] = str(path)
        finally:
            plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.7))
    bin_count = max(1, min(100, math.ceil(math.sqrt(len(values)))))
    ax.hist(values, bins=bin_count, color="#447DA1", edgecolor="white")
    ax.axvline(report["mean"], color="#B45309", label="Mean", linewidth=2)
    ax.axvline(report["median"], color="#0F766E", label="Median", linestyle="--", linewidth=2)
    ax.set(title=f"{name} - Histogram", xlabel=name, ylabel="Sample frequency")
    ax.text(0.01, -0.17, sample_label, transform=ax.transAxes, fontsize=9)
    ax.legend()
    save(fig, "histogram.png")

    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.bxp([{"med": report["median"], "q1": report["quantiles"]["p25"], "q3": report["quantiles"]["p75"],
             "whislo": report["outliers"]["lower_whisker"], "whishi": report["outliers"]["upper_whisker"], "fliers": []}],
           orientation="horizontal", showfliers=False, widths=0.45, patch_artist=True,
           boxprops={"facecolor": "#C8DCE8"}, medianprops={"color": "#0F766E", "linewidth": 2})
    ax.set(title=f"{name} - Box plot ({report['outliers']['total']['count']:,} potential outliers)", xlabel=name, yticks=[])
    save(fig, "box_plot.png")

    fig, ax = plt.subplots(figsize=(8, 4.7))
    if len(values) > 1 and np.min(values) != np.max(values):
        grid = np.linspace(np.min(values), np.max(values), 300)
        try:
            density = stats.gaussian_kde(values)(grid)
            ax.plot(grid, density, color="#0F766E", linewidth=2)
            ax.fill_between(grid, density, color="#0F766E", alpha=0.15)
        except (ValueError, np.linalg.LinAlgError):
            ax.text(0.5, 0.5, "Density estimate unavailable for this numerical sample", ha="center", transform=ax.transAxes)
    else:
        ax.axvline(values[0], color="#0F766E", linewidth=2)
        ax.text(0.5, 0.8, "Density unavailable for constant or single-value data", ha="center", transform=ax.transAxes)
    ax.set(title=f"{name} - Distribution density", xlabel=name, ylabel="Density")
    ax.text(0.01, -0.17, sample_label, transform=ax.transAxes, fontsize=9)
    save(fig, "density.png")

    fig, ax = plt.subplots(figsize=(6, 5))
    if len(values) > 1 and np.min(values) != np.max(values):
        (theoretical, observed), (slope, intercept, _) = stats.probplot(values, dist="norm")
        ax.scatter(theoretical, observed, s=10, alpha=0.45, color="#447DA1")
        ax.plot(theoretical, intercept + slope * theoretical, color="#B45309", linewidth=1.5)
    else:
        ax.text(0.5, 0.5, "Q-Q comparison unavailable for constant or single-value data", ha="center", transform=ax.transAxes)
    ax.set(title=f"{name} - Normal Q-Q plot", xlabel="Theoretical normal quantiles", ylabel="Observed quantiles")
    ax.text(0.01, -0.17, sample_label, transform=ax.transAxes, fontsize=9)
    save(fig, "qq_plot.png")
    return plots


def run_local(manifest_path: Path, storage_root: Path) -> dict[str, Any]:
    import duckdb

    dataset_id = manifest_path.stem
    profile_dir = storage_root / "layer1" / "profiling" / dataset_id
    distribution_dir = profile_dir / "distribution"
    report_path = distribution_dir / "distribution.json"
    report = {
        "dataset_id": dataset_id, "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "failed", "report_path": str(report_path),
        "statistics_scope": "All finite numerical values; percentages use valid numerical value count",
        "plot_and_normality_sample_limit": SAMPLE_LIMIT,
        "skewness_classification": "Less than -0.5 left-skewed; greater than 0.5 right-skewed; otherwise approximately symmetric",
        "columns": [], "skipped_columns": [],
    }
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        integrity = json.loads((storage_root / "layer1" / "integrity" / f"{dataset_id}.json").read_text(encoding="utf-8"))
        if manifest.get("dataset_id") != dataset_id or manifest.get("status") != "complete" or integrity.get("dataset_id") != dataset_id or integrity.get("status") != "passed":
            raise ValueError("A completed Layer 0 import and passing Layer 1 integrity report are required.")
        structural = load_profile(profile_dir, dataset_id, "structural")
        features = load_profile(profile_dir, dataset_id, "feature_selection")
        parquet_path = prepared_file(storage_root, manifest)
        source_columns = {column["name"]: column for column in structural["columns"] if not column["internal_column"]}
        decisions = {decision["column"]: decision for decision in features["decisions"]}
        if set(decisions) != set(source_columns):
            raise ValueError("Feature-selection decisions do not match the source columns.")
        retained = [name for name, decision in decisions.items() if decision["action"] == "retain"]
        temporal = [name for name, decision in decisions.items() if temporal_hint(name, source_columns[name]["inferred_type"]) != "none" or decision.get("temporal_component", "none") != "none"]
        report["retained_column_count"] = len(retained)
        with duckdb.connect() as connection:
            total_rows = connection.execute("SELECT COUNT(*) FROM read_parquet(?)", [str(parquet_path)]).fetchone()[0]
            if total_rows != structural["row_count"]:
                raise ValueError("Parquet row count changed after structural profiling.")
            for name in retained:
                if name in temporal:
                    report["skipped_columns"].append({"name": name, "reason": "Temporal input is analyzed in time_series.json."})
                    continue
                types = set(source_columns[name]["detected_type_counts"])
                if "DOUBLE" not in types or not types <= {"DOUBLE", "TEXT"}:
                    report["skipped_columns"].append({"name": name, "reason": "Retained column is not numerical."})
                    continue
                result, sample = distribution_statistics(connection, parquet_path, name, total_rows)
                if result["valid_numeric_count"] != source_columns[name]["detected_type_counts"]["DOUBLE"]:
                    raise ValueError(f"Numeric value count changed after structural profiling: {name}")
                if sample:
                    result["plots"] = create_plots(result, sample, plot_directory(distribution_dir / "plots", name))
                report["columns"].append(result)
            time_series_path = profile_dir / "time_series" / "time_series.json"
            time_report = {"dataset_id": dataset_id, "created_utc": datetime.now(timezone.utc).isoformat(),
                           "status": "complete", "report_path": str(time_series_path),
                           **profile_time_series(connection, parquet_path, source_columns, decisions, total_rows, time_series_path.parent)}
            time_series_path.parent.mkdir(parents=True, exist_ok=True)
            time_series_path.write_text(json.dumps(time_report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
            report["time_series_report"] = str(time_series_path)
        report["analyzed_column_count"] = len(report["columns"])
        report["status"] = "complete"
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    try:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    except (OSError, ValueError) as exc:
        report["status"] = "failed"
        report["report_error"] = str(exc)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", nargs="?", help="Layer 0 dataset ID or manifest path (default: latest import)")
    parser.add_argument("--skip-llm-interpretation", action="store_true", help="Calculate and save local results without calling Groq")
    args = parser.parse_args()
    storage_root = Path(__file__).resolve().parent / "original-datasets"
    try:
        manifest_path = find_manifest(storage_root, args.dataset)
        report = run_local(manifest_path, storage_root)
    except Exception as exc:
        print(f"Distribution analysis failed: {exc}", file=sys.stderr)
        return 1
    print("LAYER 1 - DISTRIBUTION ANALYSIS")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report["status"] != "complete":
        return 1
    print("LAYER 1 - TIME-SERIES ANALYSIS")
    print(Path(report["time_series_report"]).read_text(encoding="utf-8"))
    if not args.skip_llm_interpretation:
        from dotenv import load_dotenv
        load_dotenv(Path(__file__).resolve().parent / ".env")
        interpretation = interpret_time_series(manifest_path.stem, storage_root, os.getenv("GROQ_MODEL", DEFAULT_MODEL), os.getenv("GROQ_API_KEY", "").strip())
        print("LAYER 1 - LLM TIME-SERIES INTERPRETATION")
        print(json.dumps(interpretation, ensure_ascii=False, indent=2))
        return 0 if interpretation["status"] == "complete" else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
