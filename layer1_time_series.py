"""Local timestamp validation and recording-frequency checks over prepared Parquet."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from typing import Any

from layer1 import percentage, quote_identifier, temporal_hint


def timestamp_sources(columns: dict[str, Any], decisions: dict[str, Any]) -> tuple[list[dict[str, str]], list[str]]:
    components = {kind: [] for kind in ("timestamp", "date", "time", "hour", "minute")}
    for name, decision in decisions.items():
        hint = temporal_hint(name, columns[name]["inferred_type"])
        kind = hint if hint != "none" else decision.get("temporal_component", "none")
        if kind in components:
            components[kind].append(name)
    sources = [{"timestamp": name} for name in components["timestamp"]]
    warnings = []
    dates = components["date"]
    clocks = components["time"] + components["hour"]
    if len(dates) == 1 and len(clocks) == 1 and len(components["minute"]) <= 1:
        source = {"date": dates[0], "clock": clocks[0], "clock_kind": "hour" if clocks[0] in components["hour"] else "time"}
        if components["minute"] and source["clock_kind"] == "hour":
            source["minute"] = components["minute"][0]
        sources.append(source)
    else:
        sources.extend({"date": name} for name in dates)
        if clocks or components["minute"]:
            warnings.append("Unpaired or ambiguous time/hour columns: " + ", ".join(clocks + components["minute"]))
    return sources, warnings


def text_value(column: str) -> str:
    return f"NULLIF(trim(CAST({quote_identifier(column)} AS VARCHAR)), '')"


def date_expression(value: str) -> str:
    return f"CAST(COALESCE(try_strptime({value}, ['%d/%m/%Y', '%d-%m-%Y', '%d.%m.%Y', '%Y/%m/%d', '%Y-%m-%d']), TRY_CAST({value} AS TIMESTAMP)) AS DATE)"


def clock_expression(value: str, kind: str, separate_minute: bool) -> str:
    number = f"TRY_CAST({value} AS INTEGER)"
    whole = f"regexp_full_match({value}, '[0-9]+(\\.0+)?')"
    hour = f"CASE WHEN {whole} AND {number} BETWEEN 0 AND 23 THEN make_time({number}, 0, 0) END"
    compact = f"CASE WHEN {whole} AND {number} BETWEEN 0 AND 2359 AND {number} % 100 < 60 THEN make_time({number} // 100, {number} % 100, 0) END"
    if separate_minute:
        return hour
    if kind == "hour":
        return f"COALESCE(TRY_CAST({value} AS TIME), {hour}, {compact})"
    return f"COALESCE(TRY_CAST({value} AS TIME), {compact})"


def timestamp_expression(source: dict[str, str]) -> tuple[str, str]:
    values = [text_value(name) for role, name in source.items() if role != "clock_kind"]
    missing = " OR ".join(f"{value} IS NULL" for value in values)
    if "timestamp" in source:
        value = text_value(source["timestamp"])
        formats = [f"{date} {clock}" for date in ("%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y", "%Y/%m/%d") for clock in ("%H:%M:%S.%f", "%H:%M:%S", "%H:%M", "%H")]
        formats.extend(["%d/%m/%Y", "%d-%m-%Y", "%Y/%m/%d"])
        return f"COALESCE(try_strptime({value}, {formats}), CAST(TRY_CAST({value} AS TIMESTAMPTZ) AS TIMESTAMP))", missing
    date = date_expression(text_value(source["date"]))
    if "clock" not in source:
        return f"CAST({date} AS TIMESTAMP)", missing
    clock = clock_expression(text_value(source["clock"]), source["clock_kind"], "minute" in source)
    if "minute" in source:
        minute = text_value(source["minute"])
        clock = f"CASE WHEN regexp_full_match({minute}, '[0-9]+(\\.0+)?') AND TRY_CAST({minute} AS INTEGER) BETWEEN 0 AND 59 THEN {clock} + TRY_CAST({minute} AS INTEGER) * INTERVAL '1 minute' END"
    return f"({date} + ({clock}))", missing


def iso(value: Any) -> str | None:
    return value.isoformat(sep=" ") if value is not None else None


def analyze_series(connection: Any, parquet_path: Path, source: dict[str, str], total_rows: int) -> dict[str, Any]:
    expression, missing = timestamp_expression(source)
    connection.execute("SET TimeZone = 'UTC'")
    connection.execute("DROP TABLE IF EXISTS temporal_records")
    connection.execute(f"""
        CREATE TEMP TABLE temporal_records AS
        SELECT row_number() OVER () AS source_row, {expression} AS ts,
               ({missing}) AS missing_component FROM read_parquet(?)
    """, [str(parquet_path)])
    valid, missing_count, invalid, start, end, distinct = connection.execute("""
        SELECT COUNT(ts), COUNT(*) FILTER (WHERE missing_component),
               COUNT(*) FILTER (WHERE ts IS NULL AND NOT missing_component),
               MIN(ts), MAX(ts), COUNT(DISTINCT ts) FROM temporal_records
    """).fetchone()
    out_of_order = connection.execute("""
        SELECT COUNT(*) FROM (SELECT ts, LAG(ts) OVER (ORDER BY source_row) AS previous
        FROM temporal_records WHERE ts IS NOT NULL) WHERE ts < previous
    """).fetchone()[0]
    interval_counts = connection.execute("""
        WITH unique_times AS (SELECT DISTINCT ts FROM temporal_records WHERE ts IS NOT NULL),
        intervals AS (SELECT date_diff('microsecond', LAG(ts) OVER (ORDER BY ts), ts) AS duration FROM unique_times)
        SELECT duration, COUNT(*) AS frequency FROM intervals WHERE duration > 0
        GROUP BY duration ORDER BY frequency DESC, duration ASC
    """).fetchall()
    expected = interval_counts[0][0] if interval_counts else None
    result = {
        "source_columns": {role: name for role, name in source.items() if role != "clock_kind"},
        "total_rows": total_rows, "valid_timestamp_rows": valid,
        "missing_component_rows": missing_count, "invalid_timestamp_rows": invalid,
        "distinct_timestamps": distinct, "duplicate_timestamp_rows": valid - distinct,
        "out_of_order_rows": out_of_order, "start_time": iso(start), "end_time": iso(end),
        "expected_interval_seconds": expected / 1_000_000 if expected else None,
        "expected_interval_method": "Most frequent positive interval between distinct timestamps; shorter interval wins ties",
        "interval_frequencies": [{"interval_seconds": duration / 1_000_000, "count": count,
                                  "percentage": percentage(count, max(distinct - 1, 0))} for duration, count in interval_counts],
        "missing_timestamp_ranges": [], "interval_change_periods": [], "off_grid_periods": [],
        "expected_grid_count": None, "missing_timestamp_count": None, "off_grid_timestamp_count": None,
        "largest_gap": None,
    }
    if not expected:
        return result

    interval = timedelta(microseconds=expected)
    def microseconds(delta: timedelta) -> int:
        return (delta.days * 86400 + delta.seconds) * 1_000_000 + delta.microseconds

    previous = None
    previous_aligned_index = -1
    aligned_count = 0
    off_grid_count = 0
    last_change = None
    last_shift = None
    largest_gap_us = 0
    rows = connection.execute("SELECT DISTINCT ts FROM temporal_records WHERE ts IS NOT NULL ORDER BY ts")
    while batch := rows.fetchmany(50_000):
        for (timestamp,) in batch:
            if previous is not None:
                duration = microseconds(timestamp - previous)
                if duration > largest_gap_us:
                    largest_gap_us = duration
                    result["largest_gap"] = {"from": iso(previous), "to": iso(timestamp), "seconds": duration / 1_000_000}
                if duration != expected:
                    if last_change and last_change["interval_seconds"] == duration / 1_000_000:
                        last_change["end_time"] = iso(timestamp)
                        last_change["interval_count"] += 1
                    else:
                        last_change = {"start_time": iso(previous), "end_time": iso(timestamp), "interval_seconds": duration / 1_000_000, "interval_count": 1}
                        result["interval_change_periods"].append(last_change)
                else:
                    last_change = None
            elapsed = microseconds(timestamp - start)
            index, offset = divmod(elapsed, expected)
            if offset:
                off_grid_count += 1
                if last_shift and last_shift["offset_seconds"] == offset / 1_000_000 and duration <= expected:
                    last_shift["end_time"] = iso(timestamp)
                    last_shift["timestamp_count"] += 1
                else:
                    last_shift = {"start_time": iso(timestamp), "end_time": iso(timestamp), "offset_seconds": offset / 1_000_000, "timestamp_count": 1}
                    result["off_grid_periods"].append(last_shift)
            else:
                last_shift = None
                aligned_count += 1
                if index > previous_aligned_index + 1:
                    result["missing_timestamp_ranges"].append({"start_time": iso(start + interval * (previous_aligned_index + 1)),
                        "end_time": iso(start + interval * (index - 1)), "missing_count": index - previous_aligned_index - 1})
                previous_aligned_index = index
            previous = timestamp
    grid_count = microseconds(end - start) // expected + 1
    if previous_aligned_index < grid_count - 1:
        result["missing_timestamp_ranges"].append({"start_time": iso(start + interval * (previous_aligned_index + 1)),
            "end_time": iso(start + interval * (grid_count - 1)), "missing_count": grid_count - previous_aligned_index - 1})
    result.update({"expected_grid_count": grid_count, "missing_timestamp_count": grid_count - aligned_count,
                   "off_grid_timestamp_count": off_grid_count,
                   "missing_grid_percentage": percentage(grid_count - aligned_count, grid_count)})
    return result


def profile_time_series(connection: Any, parquet_path: Path, columns: dict[str, Any], decisions: dict[str, Any], total_rows: int) -> dict[str, Any]:
    sources, warnings = timestamp_sources(columns, decisions)
    return {
        "date_format_policy": "Day/month/year for ambiguous slash or dash dates; ISO accepted; timezone-aware timestamps converted to UTC",
        "grid_policy": "Expected interval inferred from mode; grid anchored to first valid timestamp. Missing ranges are compact inclusive ranges, not fabricated records.",
        "warnings": warnings,
        "series": [analyze_series(connection, parquet_path, source, total_rows) for source in sources],
    }
