"""Measurement-specific QC after human/LLM unit confirmation; all calculations are local."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from layer1 import FINITE_NUMBER_PATTERN, find_manifest, percentage, prepared_file, quote_identifier, temporal_hint
from layer1_llm import DEFAULT_MODEL, load_profile, validate_manual_units
from layer1_time_series import timestamp_expression
from unit_metadata import conversion_parameters, metadata_path, non_measurement, resolve_metadata


DEFAULT_MISSING = ["", "nan", "na", "n/a", "null", "none", "missing", "-9999", "-99999"]
PHYSICAL_LIMITS = {"wind_speed": (0, None), "wind_direction": (0, 360), "humidity": (0, 100),
                   "temperature": (-273.15, None), "pressure": (0, None), "density": (0, None),
                   "water_depth": (0, None), "turbulence_intensity": (0, None)}
DEFAULT_SETTINGS = {"window_hours": 10.0, "min_baseline": 5,
                    "stuck_hours": 24.0, "stuck_tolerance": 0.0, "drift_threshold": 3.5, "persistent_count": 3}
GLOBAL_MAD_OUTLIER_SCORE = 3.5


def clean_number(value: Any) -> Any:
    return None if isinstance(value, float) and not math.isfinite(value) else value


def iso(value: datetime | None) -> str | None:
    return value.isoformat(sep=" ") if value is not None else None


def angular_delta(value: float, reference: float) -> float:
    return (value - reference + 180) % 360 - 180


def circular_summary(sine: float | None, cosine: float | None) -> tuple[float | None, float | None]:
    if sine is None or cosine is None:
        return None, None
    resultant = min(1.0, math.hypot(sine, cosine))
    if resultant < 1e-12:
        return None, None
    return math.degrees(math.atan2(sine, cosine)) % 360, math.degrees(math.sqrt(max(0.0, -2 * math.log(resultant))))


def score_change(delta: float, dispersion: float | None, tolerance: float) -> tuple[float | None, bool]:
    if dispersion is None:
        return None, False
    if dispersion <= tolerance:
        return None, abs(delta) > tolerance
    return abs(delta) / dispersion, False


def adaptive_bounds(quartiles: list[float] | None) -> dict[str, float] | None:
    """Derive local Tukey fences from the preceding window's distribution."""
    if not quartiles or not all(math.isfinite(value) for value in quartiles):
        return None
    q1, q3 = quartiles
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return {"lower": lower, "upper": upper} if math.isfinite(lower) and math.isfinite(upper) else None


def outside_bounds(value: float, bounds: dict[str, float] | None, tolerance: float) -> bool:
    return bool(bounds and (value < bounds["lower"] - tolerance or value > bounds["upper"] + tolerance))


def rolling_bounds(row: dict[str, Any], circular: bool) -> dict[str, Any]:
    bounds = {"adaptive_rate_bounds": adaptive_bounds(row.get("baseline_rate_quartiles"))}
    if circular:
        bounds.update(adaptive_sine_bounds=adaptive_bounds(row.get("baseline_sine_quartiles")),
                      adaptive_cosine_bounds=adaptive_bounds(row.get("baseline_cosine_quartiles")))
    else:
        bounds["adaptive_level_bounds"] = adaptive_bounds(row.get("baseline_quartiles"))
    return bounds


def select_measurements(structural: dict[str, Any], features: dict[str, Any], metadata: dict[str, Any]) -> list[str]:
    columns = {column["name"]: column for column in structural["columns"] if not column["internal_column"]}
    decisions = {decision["column"]: decision for decision in features["decisions"]}
    if set(decisions) != set(columns):
        raise ValueError("Feature-selection decisions do not match the verified dataset columns.")
    return [name for name, decision in decisions.items() if decision["action"] == "retain"
            and not non_measurement(name) and temporal_hint(name, columns[name]["inferred_type"]) == "none"
            and decision.get("temporal_component", "none") == "none"
            and ("DOUBLE" in columns[name]["detected_type_counts"] or metadata["columns"].get(name, {}).get("parameter"))]


def validate_settings(settings: dict[str, Any], limits: dict[str, Any]) -> None:
    for key in ("window_hours", "stuck_hours", "drift_threshold"):
        if not math.isfinite(settings[key]) or settings[key] <= 0:
            raise ValueError(f"{key} must be positive and finite.")
    if settings["min_baseline"] < 2 or settings["persistent_count"] < 2 or not math.isfinite(settings["stuck_tolerance"]) or settings["stuck_tolerance"] < 0:
        raise ValueError("Minimum baseline and persistent count must be at least 2; stuck tolerance must be nonnegative.")
    if settings["window_hours"] < 1 / 3600:
        raise ValueError("The rolling window must be at least one second.")
    for name, rule in limits.items():
        if not isinstance(rule, dict) or set(rule) - {"min", "max", "max_rate_per_hour", "missing_tokens", "stuck_tolerance"}:
            raise ValueError(f"Invalid QC limits for {name}.")
        for key in ("min", "max", "max_rate_per_hour", "stuck_tolerance"):
            if key in rule and (not isinstance(rule[key], (float, int)) or not math.isfinite(rule[key])):
                raise ValueError(f"{name}.{key} must be a finite number.")
        if "min" in rule and "max" in rule and rule["min"] > rule["max"]:
            raise ValueError(f"Minimum exceeds maximum for {name}.")
        if rule.get("max_rate_per_hour", 1) <= 0 or rule.get("stuck_tolerance", 0) < 0:
            raise ValueError(f"Rate limit must be positive and stuck tolerance nonnegative for {name}.")
        if "missing_tokens" in rule and not isinstance(rule["missing_tokens"], list):
            raise ValueError(f"{name}.missing_tokens must be a list.")


def prepare_timestamps(connection: Any, parquet: Path, time_report: dict[str, Any], series_index: int | None) -> dict[str, Any]:
    series = time_report["series"]
    if series_index is not None and not 1 <= series_index <= len(series):
        raise ValueError("--time-series-index does not identify an available temporal series.")
    index = series_index - 1 if series_index is not None else (max(range(len(series)), key=lambda i: series[i]["valid_timestamp_rows"]) if series else None)
    chosen = series[index] if index is not None else None
    expression = "NULL::TIMESTAMP"
    if chosen:
        if not all(key in chosen for key in ("date_format", "clock_encoding", "sampling_periods")):
            raise ValueError("Run layer1_analysis.py again to regenerate chronological time-series results.")
        expression, _ = timestamp_expression(chosen["source_columns"], chosen["date_format"]["selected_order"], chosen["clock_encoding"])
    connection.execute("SET TimeZone = 'UTC'")
    connection.execute("SET preserve_insertion_order = true")
    connection.execute("CREATE TEMP TABLE qc_periods (period_id INTEGER, start_time TIMESTAMP, end_time TIMESTAMP, expected_seconds DOUBLE)")
    if chosen and chosen["sampling_periods"]:
        connection.executemany("INSERT INTO qc_periods VALUES (?, ?, ?, ?)", [(period["period"], datetime.fromisoformat(period["start_time"]),
            datetime.fromisoformat(period["end_time"]), period["interval_seconds"]) for period in chosen["sampling_periods"]])
    connection.execute(f"""
        CREATE TEMP TABLE qc_timestamps AS
        WITH source AS (SELECT ROW_NUMBER() OVER () AS source_row, {expression} AS ts FROM read_parquet(?))
        SELECT source.*, COALESCE(p.period_id, 0) AS period_id, p.expected_seconds
        FROM source LEFT JOIN qc_periods p ON source.ts BETWEEN p.start_time AND p.end_time
    """, [str(parquet)])
    return {"series_index": index + 1 if index is not None else None, "source_columns": chosen["source_columns"] if chosen else None,
            "valid_timestamp_rows": chosen["valid_timestamp_rows"] if chosen else 0,
            "selection_note": "Selected temporal series with the most valid timestamps; override with --time-series-index." if len(series) > 1 and series_index is None else None}


def physical_limits(parameter: str | None, name: str) -> tuple[float | None, float | None]:
    if parameter == "solar_radiation" and "net" not in name.casefold():
        return 0, None
    return PHYSICAL_LIMITS.get(parameter, (None, None))


def range_condition(minimum: float | None, maximum: float | None, exclusive_min: bool = False) -> str:
    conditions = []
    if minimum is not None:
        conditions.append(f"value {'<=' if exclusive_min else '<'} {float(minimum)!r}")
    if maximum is not None:
        conditions.append(f"value > {float(maximum)!r}")
    return " OR ".join(conditions) or "FALSE"


def prepare_values(connection: Any, parquet: Path, name: str, entry: dict[str, Any], rule: dict[str, Any]) -> dict[str, Any]:
    scale, offset = conversion_parameters(entry["source_unit"], entry["canonical_unit"])
    minimum, maximum = physical_limits(entry["parameter"], name)
    physical = range_condition(minimum, maximum, entry["parameter"] in {"pressure", "density"})
    sensor = range_condition(rule.get("min"), rule.get("max"))
    tokens = sorted({str(value).strip().casefold() for value in DEFAULT_MISSING + rule.get("missing_tokens", [])})
    numeric_tokens = []
    for token in tokens:
        try:
            number = float(token)
            if math.isfinite(number):
                numeric_tokens.append(number)
        except ValueError:
            pass
    identifier = quote_identifier(name)
    connection.execute("DROP TABLE IF EXISTS qc_values")
    connection.execute(f"""
        CREATE TEMP TABLE qc_values AS
        WITH source AS (SELECT ROW_NUMBER() OVER () AS source_row, CAST({identifier} AS VARCHAR) AS raw FROM read_parquet(?)),
        parsed AS (SELECT *, CASE WHEN regexp_full_match(trim(raw), ?) THEN TRY_CAST(trim(raw) AS DOUBLE) END AS number FROM source),
        converted AS (SELECT *, number * ? + ? AS value FROM parsed)
        SELECT c.source_row, c.raw, c.value, t.ts, t.period_id, t.expected_seconds,
            CASE WHEN raw IS NULL OR list_contains(?, lower(trim(raw))) OR list_contains(?, number) THEN 'missing_value'
                 WHEN value IS NULL OR NOT isfinite(value) THEN 'invalid_numeric_value'
                 WHEN {physical} THEN 'physical_range_violation'
                 WHEN {sensor} THEN 'sensor_range_violation'
                 ELSE 'valid' END AS quality_status
        FROM converted c JOIN qc_timestamps t USING(source_row)
    """, [str(parquet), FINITE_NUMBER_PATTERN, scale, offset, tokens, numeric_tokens])
    return {"source_unit": entry["source_unit"], "canonical_unit": entry["canonical_unit"], "scale": scale, "offset": offset,
            "physical_min": minimum, "physical_max": maximum, "physical_min_exclusive": entry["parameter"] in {"pressure", "density"},
            "sensor_limits": rule, "missing_tokens": tokens}


def extrema(connection: Any, value: float | None) -> dict[str, Any] | None:
    if value is None:
        return None
    count = connection.execute("SELECT COUNT(*) FROM qc_values WHERE quality_status='valid' AND value=?", [value]).fetchone()[0]
    row, timestamp, raw = connection.execute("""SELECT source_row, ts, raw FROM qc_values WHERE quality_status='valid' AND value=?
        ORDER BY ts NULLS LAST, source_row LIMIT 1""", [value]).fetchone()
    last_row, last_timestamp = connection.execute("""SELECT source_row, ts FROM qc_values WHERE quality_status='valid' AND value=?
        ORDER BY ts DESC NULLS LAST, source_row DESC LIMIT 1""", [value]).fetchone()
    return {"value": value, "original_value": raw, "source_row": row, "timestamp": iso(timestamp), "occurrences": count,
            "last_source_row": last_row, "last_timestamp": iso(last_timestamp)}


def column_statistics(connection: Any, circular: bool) -> dict[str, Any]:
    counts = dict(connection.execute("SELECT quality_status, COUNT(*) FROM qc_values GROUP BY quality_status").fetchall())
    cursor = connection.execute("""SELECT COUNT(*) AS valid_count, MIN(value) AS minimum, MAX(value) AS maximum,
        AVG(value) AS mean, MEDIAN(value) AS median, STDDEV_POP(value) AS standard_deviation, VAR_POP(value) AS variance,
        MAD(value) AS mad, QUANTILE_CONT(value, [0.05, 0.25, 0.5, 0.75, 0.95]) AS quantiles,
        AVG(SIN(RADIANS(value))) AS sine, AVG(COS(RADIANS(value))) AS cosine FROM qc_values WHERE quality_status='valid'""")
    stats = dict(zip((item[0] for item in cursor.description), cursor.fetchone()))
    stats["minimum_location"] = extrema(connection, stats["minimum"])
    stats["maximum_location"] = extrema(connection, stats["maximum"])
    sine, cosine = stats.pop("sine"), stats.pop("cosine")
    if circular:
        center, dispersion = circular_summary(sine, cosine)
        stats.update(mean=None, median=None, standard_deviation=None, variance=None, mad=None, quantiles=None,
                     circular_mean=center, circular_standard_deviation=dispersion, iqr=None, range=None)
    else:
        stats["iqr"] = stats["quantiles"][3] - stats["quantiles"][1] if stats["quantiles"] else None
        stats["range"] = stats["maximum"] - stats["minimum"] if stats["minimum"] is not None else None
        if stats["quantiles"]:
            stats["quantiles"] = dict(zip(("p05", "p25", "p50", "p75", "p95"), stats["quantiles"]))
    stats["counts"] = {key: counts.get(key, 0) for key in ("valid", "missing_value", "invalid_numeric_value", "physical_range_violation", "sensor_range_violation")}
    stats["total_rows"] = sum(counts.values())
    stats["quality_percentages"] = {key: percentage(count, stats["total_rows"]) for key, count in stats["counts"].items()}
    return {key: clean_number(value) for key, value in stats.items()}


def prepare_rolling(connection: Any, settings: dict[str, Any], circular: bool) -> None:
    window = round(settings["window_hours"] * 3_600_000_000)
    half = max(1, window // 2)
    if circular:
        aggregates = """AVG(SIN(RADIANS(value))) OVER prior AS base_sin, AVG(COS(RADIANS(value))) OVER prior AS base_cos,
            QUANTILE_CONT(SIN(RADIANS(value)), [0.25, 0.75]) OVER prior AS baseline_sine_quartiles,
            QUANTILE_CONT(COS(RADIANS(value)), [0.25, 0.75]) OVER prior AS baseline_cosine_quartiles,
            AVG(SIN(RADIANS(value))) OVER older AS old_sin, AVG(COS(RADIANS(value))) OVER older AS old_cos,
            AVG(SIN(RADIANS(value))) OVER recent AS recent_sin, AVG(COS(RADIANS(value))) OVER recent AS recent_cos"""
    else:
        aggregates = """AVG(value) OVER prior AS baseline_mean, MEDIAN(value) OVER prior AS baseline_median,
            STDDEV_POP(value) OVER prior AS baseline_sd, MAD(value) OVER prior AS baseline_mad,
            QUANTILE_CONT(value, [0.25, 0.75]) OVER prior AS baseline_quartiles,
            MEDIAN(value) OVER older AS older_median, MAD(value) OVER older AS older_mad, STDDEV_POP(value) OVER older AS older_sd,
            MEDIAN(value) OVER recent AS recent_median,
            REGR_SLOPE(value, EPOCH(ts) / 3600) OVER full_window AS trend_per_hour"""
    delta = "(((value - previous_value + 180) % 360 + 360) % 360) - 180" if circular else "value - previous_value"
    connection.execute("DROP TABLE IF EXISTS qc_rolling")
    connection.execute(f"""
        CREATE TEMP TABLE qc_rolling AS
        WITH unique_values AS (SELECT * FROM qc_values WHERE quality_status='valid' AND ts IS NOT NULL
            QUALIFY ROW_NUMBER() OVER (PARTITION BY ts ORDER BY source_row)=1),
        lagged AS (SELECT *, LAG(ts) OVER (ORDER BY ts) AS prior_ts, LAG(period_id) OVER (ORDER BY ts) AS prior_period FROM unique_values),
        segmented AS (SELECT *, SUM(CASE WHEN prior_ts IS NULL OR period_id <> prior_period OR
            date_diff('microsecond', prior_ts, ts) > LEAST({window}, COALESCE(expected_seconds * 1500000, {window}))
            THEN 1 ELSE 0 END) OVER (ORDER BY ts) AS segment_id FROM lagged),
        previous AS (SELECT *, LAG(value) OVER (PARTITION BY segment_id ORDER BY ts) AS previous_value,
            LAG(ts) OVER (PARTITION BY segment_id ORDER BY ts) AS previous_time,
            LAG(source_row) OVER (PARTITION BY segment_id ORDER BY ts) AS previous_row FROM segmented),
        rates AS (SELECT *, CASE WHEN previous_time IS NOT NULL THEN ({delta}) /
            (date_diff('microsecond', previous_time, ts) / 3600000000.0) END AS observed_rate FROM previous)
        SELECT source_row, segment_id, previous_value, previous_time, previous_row,
            COUNT(*) OVER prior AS baseline_count, COUNT(*) OVER older AS older_count, COUNT(*) OVER recent AS recent_count,
            COUNT(observed_rate) OVER prior AS rate_baseline_count, MEDIAN(observed_rate) OVER prior AS baseline_rate_median,
            MAD(observed_rate) OVER prior AS baseline_rate_mad, STDDEV_POP(observed_rate) OVER prior AS baseline_rate_sd,
            QUANTILE_CONT(observed_rate, [0.25, 0.75]) OVER prior AS baseline_rate_quartiles,
            {aggregates}
        FROM rates WINDOW
            prior AS (PARTITION BY segment_id ORDER BY ts RANGE BETWEEN INTERVAL '{window} microseconds' PRECEDING AND INTERVAL '1 microsecond' PRECEDING),
            older AS (PARTITION BY segment_id ORDER BY ts RANGE BETWEEN INTERVAL '{window} microseconds' PRECEDING AND INTERVAL '{half + 1} microseconds' PRECEDING),
            recent AS (PARTITION BY segment_id ORDER BY ts RANGE BETWEEN INTERVAL '{half} microseconds' PRECEDING AND CURRENT ROW),
            full_window AS (PARTITION BY segment_id ORDER BY ts RANGE BETWEEN INTERVAL '{window} microseconds' PRECEDING AND CURRENT ROW)
    """)


def issue(code: str, reason: str, severity: str = "warning", **details: Any) -> dict[str, Any]:
    return {"code": code, "severity": severity, "reason": reason, **{key: clean_number(value) for key, value in details.items()}}


def point_issues(row: dict[str, Any], stats: dict[str, Any], settings: dict[str, Any], rule: dict[str, Any], circular: bool) -> tuple[list[dict[str, Any]], float | None]:
    status, value = row["quality_status"], row["value"]
    if status != "valid":
        messages = {"missing_value": "Blank, null or configured missing-value indicator.",
                    "invalid_numeric_value": "Value cannot be parsed as a finite number.",
                    "physical_range_violation": "Canonical value is outside physical measurement limits.",
                    "sensor_range_violation": "Canonical value is outside configured sensor limits."}
        return [issue(status, messages[status], "error" if status in {"invalid_numeric_value", "physical_range_violation"} else "warning")], None
    flags = []
    tolerance = max(1e-9, rule.get("stuck_tolerance", settings["stuck_tolerance"]))
    if not circular and stats["quantiles"]:
        q1, q3 = stats["quantiles"]["p25"], stats["quantiles"]["p75"]
        iqr = q3 - q1
        if value < q1 - 1.5 * iqr or value > q3 + 1.5 * iqr:
            flags.append(issue("iqr_outlier", "Value is outside the global 1.5 IQR fences.", lower_fence=q1 - 1.5 * iqr, upper_fence=q3 + 1.5 * iqr))
        if stats["mad"] and stats["mad"] > tolerance:
            robust_score = abs(value - stats["median"]) / (1.4826 * stats["mad"])
            if robust_score >= GLOBAL_MAD_OUTLIER_SCORE:
                flags.append(issue("mad_outlier", "Value is unusually distant from the full-column median.", robust_score=robust_score))
    if row["segment_id"] is None:
        return flags, None
    delta_function = angular_delta if circular else lambda a, b: a - b
    rate = None
    if row["previous_time"] is not None:
        elapsed_hours = (row["ts"] - row["previous_time"]).total_seconds() / 3600
        if elapsed_hours > 0:
            delta = delta_function(value, row["previous_value"])
            rate = clean_number(delta / elapsed_hours)
            if rate is not None and rule.get("max_rate_per_hour") is not None and abs(rate) > rule["max_rate_per_hour"]:
                flags.append(issue("rate_limit", "Rate of change exceeds the configured canonical-unit limit.", rate_per_hour=rate, limit=rule["max_rate_per_hour"], previous_row=row["previous_row"], previous_timestamp=iso(row["previous_time"])))
    if row["baseline_count"] >= settings["min_baseline"] and rate is not None and row["rate_baseline_count"] >= settings["min_baseline"]:
        bounds = rolling_bounds(row, circular)
        if circular:
            center, spread = circular_summary(row["base_sin"], row["base_cos"])
            unusual_level = outside_bounds(math.sin(math.radians(value)), bounds["adaptive_sine_bounds"], 1e-9) or outside_bounds(math.cos(math.radians(value)), bounds["adaptive_cosine_bounds"], 1e-9)
            details = {"rolling_circular_mean": center, "rolling_circular_sd": spread}
        else:
            center = row["baseline_median"]
            unusual_level = outside_bounds(value, bounds["adaptive_level_bounds"], tolerance)
            details = {"rolling_mean": row["baseline_mean"], "rolling_median": center, "rolling_mad": row["baseline_mad"], "rolling_standard_deviation": row["baseline_sd"]}
        if outside_bounds(rate, bounds["adaptive_rate_bounds"], tolerance):
            delta = delta_function(value, center) if center is not None else None
            code = "potential_spike" if unusual_level else "abrupt_change"
            reason = "Measurement level and rate of change are outside adaptive preceding-window bounds." if unusual_level else "Abrupt rate of change is outside the adaptive preceding-window bounds."
            flags.append(issue(code, reason, direction="upward" if rate > 0 else "downward", change_from_baseline=delta,
                baseline_count=row["baseline_count"], rate_per_hour=rate, rolling_rate_median=row["baseline_rate_median"], **bounds, **details))
    if row["older_count"] >= settings["min_baseline"] and row["recent_count"] >= settings["min_baseline"]:
        if circular:
            older, spread = circular_summary(row["old_sin"], row["old_cos"])
            recent, _ = circular_summary(row["recent_sin"], row["recent_cos"])
        else:
            older, recent = row["older_median"], row["recent_median"]
            spread = 1.4826 * row["older_mad"] if row["older_mad"] and row["older_mad"] > tolerance else row["older_sd"]
        if older is not None and recent is not None:
            change = delta_function(recent, older)
            score, constant_delta = score_change(change, spread, tolerance)
            global_spread = stats.get("circular_standard_deviation") if circular else stats.get("iqr")
            material_change = abs(change) > max(tolerance, 0.1 * (global_spread or 0))
            if material_change and (constant_delta or (score is not None and score >= settings["drift_threshold"])):
                flags.append(issue("potential_level_shift_or_drift", "Recent rolling center differs from the earlier rolling window; investigate a possible level shift or drift.",
                    "info", older_center=older, recent_center=recent, change=change, score=score, trend_per_hour=clean_number(row.get("trend_per_hour"))))
    return flags, rate


class PeriodTracker:
    """Collect consecutive suspicious or constant observations, respecting recording segments."""

    def __init__(self, minimum_count: int, minimum_hours: float = 0):
        self.minimum_count = minimum_count
        self.minimum_hours = minimum_hours
        self.current = None
        self.periods: list[dict[str, Any]] = []

    def close(self) -> None:
        if self.current:
            event = self.current
            duration = (event["end"] - event["start"]).total_seconds() / 3600
            if event["count"] >= self.minimum_count and duration >= self.minimum_hours:
                self.periods.append({"start_time": iso(event["start"]), "end_time": iso(event["end"]), "start_row": event["start_row"],
                    "end_row": event["end_row"], "observations": event["count"], "duration_hours": duration,
                    "first_value": event["first_value"], "last_value": event["last_value"],
                    "first_original_value": event["first_raw"], "last_original_value": event["last_raw"]})
        self.current = None

    def add(self, row: dict[str, Any], active: bool, same_value: bool = True) -> None:
        if self.current and (not active or not same_value or row["segment_id"] != self.current["segment_id"]):
            self.close()
        if not active:
            return
        if self.current is None:
            self.current = {"start": row["ts"], "start_row": row["source_row"], "segment_id": row["segment_id"],
                            "first_value": row["value"], "first_raw": row["raw"], "count": 0}
        self.current.update(end=row["ts"], end_row=row["source_row"], last_value=row["value"], last_raw=row["raw"], count=self.current["count"] + 1)


def plot_qc(name: str, unit: str, points: list, flagged: list, stats: dict[str, Any], periods: dict[str, Any], path: Path, timed: bool) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates

    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(11, 5))
    if points:
        points.sort(key=lambda item: item[0])
        x_values, y_values = [], []
        previous_segment = None
        for x, value, segment in points:
            if timed and previous_segment is not None and segment != previous_segment:
                x_values.append(x)
                y_values.append(None)
            x_values.append(x)
            y_values.append(value)
            previous_segment = segment
        ax.plot(x_values, y_values, color="#477B9E", linewidth=0.9, label="Valid measurements (plotted sample)")
    if flagged:
        ax.scatter([item[0] for item in flagged], [item[1] for item in flagged], color="#B33C21", s=17, alpha=0.75, label="Warning/error (sample)")
    for label, key, color in (("Peak", "maximum_location", "#713F91"), ("Minimum", "minimum_location", "#137D66")):
        location = stats[key]
        if location and (not timed or location["timestamp"]):
            x = datetime.fromisoformat(location["timestamp"]) if timed else location["source_row"]
            ax.scatter([x], [location["value"]], marker="D", color=color, s=55, zorder=4, label=label)
    if timed:
        for key, color in (("stuck_sensor_periods", "#F3CC76"), ("persistent_anomaly_periods", "#F0A8A0"), ("drift_periods", "#B5D4C4")):
            for i, period in enumerate(periods[key][:200]):
                ax.axvspan(datetime.fromisoformat(period["start_time"]), datetime.fromisoformat(period["end_time"]), color=color, alpha=0.22,
                           label=key.replace("_", " ").title() if i == 0 else None)
        ax.xaxis_date()
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax.xaxis.get_major_locator()))
    if not points and not flagged:
        ax.text(0.5, 0.5, "No valid measurements available", transform=ax.transAxes, ha="center")
    ax.set(title=f"{name} - measurement QC", xlabel="Date / time" if timed else "Prepared source row", ylabel=f"Value ({unit})")
    ax.grid(True, alpha=0.2)
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    try:
        fig.savefig(path, dpi=150)
    finally:
        plt.close(fig)
    return str(path)


def analyze_column(connection: Any, parquet: Path, name: str, entry: dict[str, Any], settings: dict[str, Any],
                   rule: dict[str, Any], total_rows: int, issue_stream: Any, rolling_stream: Any, plot_path: Path) -> dict[str, Any]:
    conversion = prepare_values(connection, parquet, name, entry, rule)
    circular = entry["parameter"] == "wind_direction"
    stats = column_statistics(connection, circular)
    if stats["total_rows"] != total_rows:
        raise RuntimeError(f"QC source row count did not reconcile for {name}.")
    prepare_rolling(connection, settings, circular)
    temporal_count = connection.execute("SELECT COUNT(*) FROM qc_rolling").fetchone()[0]
    timed = temporal_count > 0
    cursor = connection.execute("SELECT v.*, r.* EXCLUDE(source_row) FROM qc_values v LEFT JOIN qc_rolling r USING(source_row) ORDER BY v.ts NULLS LAST, v.source_row")
    fields = [field[0] for field in cursor.description]
    count_by_code = Counter()
    affected_rows = 0
    warning_error_rows = 0
    point_count = 0
    points, flagged_points = [], []
    stride = max(1, math.ceil(total_rows / 10000))
    flagged_seen = 0
    randomizer = random.Random(42)
    stuck = PeriodTracker(2, settings["stuck_hours"])
    persistent = PeriodTracker(settings["persistent_count"])
    drift = PeriodTracker(settings["persistent_count"])
    rate_max = None
    baseline_evaluated = 0
    tolerance = rule.get("stuck_tolerance", settings["stuck_tolerance"])
    last_position = None
    while batch := cursor.fetchmany(50_000):
        for values in batch:
            row = dict(zip(fields, values))
            flags, rate = point_issues(row, stats, settings, rule, circular)
            if row["segment_id"] is not None:
                stuck_difference = (angular_delta(row["value"], stuck.current["first_value"]) if circular else row["value"] - stuck.current["first_value"]) if stuck.current else 0
                zero_expected = entry["parameter"] in {"water_depth", "solar_radiation"} and abs(row["value"]) <= tolerance
                stuck.add(row, not zero_expected, abs(stuck_difference) <= tolerance)
                codes = {flag["code"] for flag in flags}
                persistent.add(row, any(flag["severity"] in {"warning", "error"} for flag in flags))
                drift.add(row, "potential_level_shift_or_drift" in codes)
                if rate is not None and (rate_max is None or abs(rate) > abs(rate_max["rate_per_hour"])):
                    rate_max = {"rate_per_hour": rate, "source_row": row["source_row"], "timestamp": iso(row["ts"]),
                                "previous_row": row["previous_row"], "previous_timestamp": iso(row["previous_time"])}
                baseline_evaluated += int(row["baseline_count"] >= settings["min_baseline"] and row["rate_baseline_count"] >= settings["min_baseline"])
                metrics = {"column": name, "source_row": row["source_row"], "timestamp": iso(row["ts"]),
                    "original_value": row["raw"], "canonical_value": row["value"], "canonical_unit": entry["canonical_unit"],
                    "segment_id": row["segment_id"], "window_hours": settings["window_hours"], "baseline_count": row["baseline_count"],
                    "older_count": row["older_count"], "recent_count": row["recent_count"], "previous_row": row["previous_row"],
                    "previous_timestamp": iso(row["previous_time"]), "rate_per_hour": rate, "rate_baseline_count": row["rate_baseline_count"],
                    "baseline_rate_median": clean_number(row["baseline_rate_median"]), "baseline_rate_mad": clean_number(row["baseline_rate_mad"]),
                    "baseline_rate_sd": clean_number(row["baseline_rate_sd"]), "issue_codes": [flag["code"] for flag in flags]}
                metrics["adaptive_detection_ready"] = row["baseline_count"] >= settings["min_baseline"] and row["rate_baseline_count"] >= settings["min_baseline"]
                metrics.update(rolling_bounds(row, circular) if metrics["adaptive_detection_ready"] else
                               dict.fromkeys(rolling_bounds(row, circular)))
                if circular:
                    center, spread = circular_summary(row["base_sin"], row["base_cos"])
                    older, _ = circular_summary(row["old_sin"], row["old_cos"])
                    recent, _ = circular_summary(row["recent_sin"], row["recent_cos"])
                    metrics.update(rolling_circular_mean=center, rolling_circular_sd=spread, older_circular_mean=older, recent_circular_mean=recent)
                else:
                    metrics.update({key: clean_number(row[key]) for key in ("baseline_mean", "baseline_median", "baseline_sd", "baseline_mad", "older_median", "older_mad", "recent_median", "trend_per_hour")})
                rolling_stream.write(json.dumps(metrics, ensure_ascii=False, allow_nan=False) + "\n")
            if flags:
                affected_rows += 1
                warning_error = any(flag["severity"] in {"warning", "error"} for flag in flags)
                warning_error_rows += int(warning_error)
                record = {"column": name, "source_row": row["source_row"], "timestamp": iso(row["ts"]), "original_value": row["raw"],
                    "source_unit": entry["source_unit"], "canonical_value": clean_number(row["value"]), "canonical_unit": entry["canonical_unit"],
                    "has_warning_or_error": warning_error, "issues": flags}
                # The complete row-level result is written locally, avoiding an unbounded in-memory report.
                issue_stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                count_by_code.update(flag["code"] for flag in flags)
            x = row["ts"] if timed else row["source_row"]
            if x is not None and row["value"] is not None and math.isfinite(row["value"]):
                point = (x, row["value"], row["segment_id"])
                if row["quality_status"] == "valid" and (not timed or row["segment_id"] is not None):
                    if point_count % stride == 0:
                        points.append(point)
                    point_count += 1
                    last_position = point
                if any(flag["severity"] in {"warning", "error"} for flag in flags):
                    flagged_seen += 1
                    if len(flagged_points) < 2000:
                        flagged_points.append(point)
                    else:
                        destination = randomizer.randrange(flagged_seen)
                        if destination < len(flagged_points):
                            flagged_points[destination] = point
    if last_position and (not points or points[-1] != last_position):
        points.append(last_position)
    for tracker in (stuck, persistent, drift):
        tracker.close()
    periods = {"stuck_sensor_periods": stuck.periods, "persistent_anomaly_periods": persistent.periods, "drift_periods": drift.periods}
    period_counts = {key: len(value) for key, value in periods.items()}
    comment = f"{affected_rows} rows have point-level QC flags." if affected_rows else "No point-level QC issues detected."
    if not any(period_counts.values()):
        comment += " No stuck sensor, persistent anomaly or drift periods detected."
    if not timed:
        comment += " Temporal checks unavailable for this measurement."
    elif not baseline_evaluated:
        comment += " Insufficient preceding observations and rates for adaptive spike detection in the selected window."
    return {"column": name, "parameter": entry["parameter"], "unit_conversion": conversion, "statistics": stats,
        "temporal_observation_count": temporal_count, "rolling_baseline_evaluated_count": baseline_evaluated,
        "point_issue_counts": dict(count_by_code), "point_issue_percentages": {key: percentage(count, total_rows) for key, count in count_by_code.items()}, "affected_rows": affected_rows,
        "warning_error_rows": warning_error_rows, "warning_error_percentage": percentage(warning_error_rows, total_rows),
        "affected_percentage": percentage(affected_rows, total_rows), "largest_absolute_rate_of_change": rate_max,
        "period_counts": period_counts, **periods, "comment": comment,
        "plot": plot_qc(name, entry["canonical_unit"], points, flagged_points, stats, periods, plot_path, timed),
        "plot_valid_points": len(points), "plot_warning_error_points": len(flagged_points), "total_plottable_warning_error_points": flagged_seen}


def run_local(manifest_path: Path, storage_root: Path, settings: dict[str, Any], limits: dict[str, Any],
              validate_units: Callable[[list[dict[str, Any]]], dict[str, Any]], prompt: Callable[[str], str] = input,
              series_index: int | None = None, quiet: bool = False) -> dict[str, Any]:
    import duckdb
    from layer1_analysis import plot_directory
    from unit_metadata import update_profile_metadata

    dataset_id = manifest_path.stem
    profile_dir = storage_root / "layer1" / "profiling" / dataset_id
    report_path = profile_dir / "quality_control.json"
    output = profile_dir / "quality_control"
    issue_path = output / "issue_records.jsonl"
    temporary_issues = output / "issue_records.tmp"
    rolling_path = output / "rolling_metrics.jsonl"
    temporary_rolling = output / "rolling_metrics.tmp"
    report = {"dataset_id": dataset_id, "created_utc": datetime.now(timezone.utc).isoformat(), "status": "failed",
        "report_path": str(report_path), "unit_metadata": str(metadata_path(storage_root, dataset_id)), "settings": settings,
        "calculation_policy": "All QC computed locally; canonical values are temporary and Parquet is unchanged. Point flags and sustained periods are potential issues, not automatic corrections.",
        "rolling_policy": "Preceding time window and minimum baseline observations. Adaptive Tukey fences are recalculated from local quartiles of measurement values and rates at each observation. Angular levels use sine/cosine quartiles. A spike is an unusual level with an unusual rate; unusual rates alone are abrupt changes. Recording periods and gaps break temporal continuity. Informational drift compares adjacent half-windows.",
        "columns": []}
    try:
        validate_settings(settings, limits)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        integrity = json.loads((storage_root / "layer1" / "integrity" / f"{dataset_id}.json").read_text(encoding="utf-8"))
        if manifest.get("dataset_id") != dataset_id or manifest.get("status") != "complete" or integrity.get("status") != "passed" or integrity.get("dataset_id") != dataset_id:
            raise ValueError("QC requires a completed import and passing Layer 1 integrity verification.")
        structural = load_profile(profile_dir, dataset_id, "structural")
        features = load_profile(profile_dir, dataset_id, "feature_selection")
        load_profile(profile_dir / "distribution", dataset_id, "distribution")
        temporal = load_profile(profile_dir / "time_series", dataset_id, "time_series")
        parquet = prepared_file(storage_root, manifest)
        metadata = update_profile_metadata(storage_root, structural, manifest)
        selected = select_measurements(structural, features, metadata)
        unknown_limits = set(limits) - set(selected)
        if unknown_limits:
            raise ValueError(f"QC limits refer to columns outside retained measurements: {', '.join(sorted(unknown_limits))}")
        print("Confirming units for retained measurement columns before QC.")
        metadata = resolve_metadata(storage_root, structural, manifest, selected, validate_units, prompt)
        report["unit_confirmation_status"] = metadata["status"]
        if metadata["status"] != "confirmed":
            report["status"] = "awaiting_unit_confirmation"
            report["pending_columns"] = metadata["pending_columns"]
            report["error"] = metadata.get("unit_validation_error", "Unit confirmation paused; rerun layer1_qc.py to continue.")
        else:
            selected = [name for name in selected if metadata["columns"][name].get("qc_required")]
            report["analyzed_columns"] = selected
            output.mkdir(parents=True, exist_ok=True)
            with duckdb.connect() as connection, temporary_issues.open("w", encoding="utf-8") as stream, temporary_rolling.open("w", encoding="utf-8") as rolling_stream:
                report["temporal_source"] = prepare_timestamps(connection, parquet, temporal, series_index)
                total_rows = connection.execute("SELECT COUNT(*) FROM qc_timestamps").fetchone()[0]
                if total_rows != structural["row_count"]:
                    raise RuntimeError("QC source row count differs from the verified structural report.")
                report["total_rows"] = total_rows
                for i, name in enumerate(selected, 1):
                    if quiet:
                        completed = i - 1
                        if sys.stdout.isatty():
                            percent = round(100 * completed / len(selected))
                            filled = round(20 * completed / len(selected))
                            print(f"\r  Measurement QC [{'#' * filled}{'-' * (20 - filled)}] {percent:3d}% ({completed}/{len(selected)})", end="", flush=True)
                        elif completed == 0:
                            print(f"  Calculating QC for {len(selected)} measurements.", flush=True)
                    else:
                        print(f"QC measurement {i}/{len(selected)}: {name}")
                    result = analyze_column(connection, parquet, name, metadata["columns"][name], settings, limits.get(name, {}),
                        total_rows, stream, rolling_stream, plot_directory(output / "plots", name) / "measurement_qc.png")
                    report["columns"].append(result)
                if quiet and selected and sys.stdout.isatty():
                    print(f"\r  Measurement QC [{'#' * 20}] 100% ({len(selected)}/{len(selected)})", flush=True)
            temporary_issues.replace(issue_path)
            temporary_rolling.replace(rolling_path)
            with duckdb.connect() as connection:
                affected, warnings = connection.execute("""SELECT COUNT(DISTINCT source_row), COUNT(DISTINCT source_row) FILTER (WHERE has_warning_or_error)
                    FROM read_json(?, format='newline_delimited', columns={'source_row':'BIGINT','has_warning_or_error':'BOOLEAN'})""", [str(issue_path)]).fetchone() if issue_path.stat().st_size else (0, 0)
            totals = Counter()
            period_totals = Counter()
            for column in report["columns"]:
                totals.update(column["point_issue_counts"])
                period_totals.update(column["period_counts"])
            report.update(status="complete", issue_records=str(issue_path), rolling_metrics=str(rolling_path), point_issue_counts=dict(totals),
                          period_counts=dict(period_totals),
                          unique_affected_rows=affected, affected_rows_percentage=percentage(affected, total_rows),
                          unique_warning_error_rows=warnings, warning_error_rows_percentage=percentage(warnings, total_rows),
                          analyzed_column_count=len(selected), comment="No point-level QC issues detected." if not affected else f"{affected} unique prepared rows have point-level QC flags.")
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        temporary_issues.unlink(missing_ok=True)
        temporary_rolling.unlink(missing_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return report


def prompt_window_hours(prompt: Callable[[str], str] = input) -> float:
    default = DEFAULT_SETTINGS["window_hours"]
    while True:
        try:
            answer = prompt(f"Rolling analysis window (hours) [{default:g}]: ").strip()
        except (EOFError, KeyboardInterrupt) as exc:
            raise ValueError("QC stopped before selecting the rolling window.") from exc
        if answer.casefold() in {"pause", "quit", "exit"}:
            raise ValueError("QC paused before selecting the rolling window.")
        if not answer:
            return default
        try:
            hours = float(answer)
            if math.isfinite(hours) and hours >= 1 / 3600:
                return hours
        except ValueError:
            pass
        print("Enter a positive number of hours (minimum one second).")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", nargs="?", help="Layer 0 dataset ID or manifest path (default: latest import)")
    parser.add_argument("--limits-file", type=Path, help="JSON object keyed by column; min/max/max_rate_per_hour/missing_tokens/stuck_tolerance in canonical units")
    parser.add_argument("--time-series-index", type=int, help="One-based temporal series selection")
    parser.add_argument("--quiet", action="store_true", help="Show interactive prompts and concise QC progress without printing the full report")
    for key, default in DEFAULT_SETTINGS.items():
        if key == "window_hours":
            parser.add_argument("--window-hours", type=float, help="Optional window override; otherwise prompted in the terminal")
            continue
        parser.add_argument("--" + key.replace("_", "-"), type=type(default), default=default)
    args = parser.parse_args()
    settings = {key: getattr(args, key) for key in DEFAULT_SETTINGS}
    storage = Path(__file__).resolve().parent / "original-datasets"
    try:
        from dotenv import load_dotenv
        load_dotenv(Path(__file__).resolve().parent / ".env")
        model = os.getenv("GROQ_MODEL", DEFAULT_MODEL)
        key = os.getenv("GROQ_API_KEY", "").strip()
        limits = json.loads(args.limits_file.read_text(encoding="utf-8")) if args.limits_file else {}
        if not isinstance(limits, dict):
            raise ValueError("Limits file must contain a JSON object keyed by column name.")
        manifest_path = find_manifest(storage, args.dataset)
        if settings["window_hours"] is None:
            settings["window_hours"] = prompt_window_hours()
        report = run_local(manifest_path, storage, settings, limits, lambda columns: validate_manual_units(columns, model, key), series_index=args.time_series_index, quiet=args.quiet)
    except Exception as exc:
        print(f"Measurement QC failed: {exc}", file=sys.stderr)
        return 1
    if not args.quiet:
        print("LAYER 1 - MEASUREMENT-SPECIFIC QUALITY CONTROL")
        print(json.dumps(report, ensure_ascii=False, indent=2))
    elif report["status"] != "complete":
        print(f"Measurement QC stopped: {report.get('error', report['status'])}", file=sys.stderr)
    return 0 if report["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())

