"""Identify chronological sampling periods and timestamp irregularities locally."""

from __future__ import annotations

from collections import Counter
from bisect import bisect_left
from datetime import datetime, timedelta
from itertools import groupby
from pathlib import Path
from typing import Any

from layer1 import percentage, quote_identifier, temporal_hint


MIN_REGIME_INTERVALS = 2
MICROSECONDS_PER_SECOND = 1_000_000


def timestamp_sources(columns: dict[str, Any], decisions: dict[str, Any]) -> tuple[list[dict[str, str]], list[str]]:
    components = {kind: [] for kind in ("timestamp", "date", "time", "hour", "minute")}
    for name, decision in decisions.items():
        hint = temporal_hint(name, columns[name]["inferred_type"])
        kind = hint if hint != "none" else decision.get("temporal_component", "none")
        if kind in components:
            components[kind].append(name)
    sources = [{"timestamp": name} for name in components["timestamp"]]
    dates = components["date"]
    clocks = components["time"] + components["hour"]
    minutes = components["minute"]
    warnings = []
    if len(dates) == 1 and len(clocks) == 1 and len(minutes) <= 1:
        source = {"date": dates[0], "clock": clocks[0], "clock_kind": "hour" if clocks[0] in components["hour"] else "time"}
        if minutes and source["clock_kind"] == "hour":
            source["minute"] = minutes[0]
        elif minutes:
            warnings.append(f"Separate minute column {minutes[0]} was not combined with a complete clock column.")
        sources.append(source)
    else:
        sources.extend({"date": name} for name in dates)
        if clocks or minutes:
            warnings.append("Unpaired or ambiguous time/hour columns: " + ", ".join(clocks + minutes))
    return sources, warnings


def text_value(column: str) -> str:
    return f"NULLIF(trim(CAST({quote_identifier(column)} AS VARCHAR)), '')"


def date_formats(order: str, combined: bool) -> list[str]:
    day_month = ["%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y"]
    month_day = ["%m/%d/%Y", "%m-%d-%Y", "%m.%d.%Y"]
    dates = (day_month if order == "DMY" else month_day) + ["%Y/%m/%d", "%Y-%m-%d"]
    if not combined:
        return dates
    return [f"{date}{separator}{clock}" for date in dates for separator in (" ", "T")
            for clock in ("%H:%M:%S.%f", "%H:%M:%S", "%H:%M", "%H")] + dates


def parsed_date(value: str, order: str, combined: bool) -> str:
    if not combined:
        return f"CAST(try_strptime({value}, {date_formats(order, False)}) AS TIMESTAMP)"
    # 24:00 is the beginning of the following day, not an invalid clock.
    rollover = f"regexp_matches({value}, '[T ]24:00(:00(\\.0+)?)?$')"
    normalized = f"CASE WHEN {rollover} THEN regexp_replace({value}, '24:00(:00(\\.0+)?)?$', '00:00') ELSE {value} END"
    parsed = f"COALESCE(try_strptime({normalized}, {date_formats(order, True)}), CAST(TRY_CAST({normalized} AS TIMESTAMPTZ) AS TIMESTAMP))"
    return f"({parsed} + CASE WHEN {rollover} THEN INTERVAL '1 day' ELSE INTERVAL '0 days' END)"


def infer_date_order(connection: Any, path: Path, source: dict[str, str]) -> dict[str, Any]:
    combined = "timestamp" in source
    value = text_value(source["timestamp"] if combined else source["date"])
    dmy, mdy, ambiguous = connection.execute(f"""
        WITH parsed AS (SELECT {parsed_date(value, 'DMY', combined)} AS dmy,
                              {parsed_date(value, 'MDY', combined)} AS mdy FROM read_parquet(?))
        SELECT COUNT(dmy), COUNT(mdy), COUNT(*) FILTER (WHERE dmy IS NOT NULL AND mdy IS NOT NULL AND dmy <> mdy)
        FROM parsed
    """, [str(path)]).fetchone()
    order = "MDY" if mdy > dmy else "DMY"
    return {"selected_order": order, "dmy_parseable_rows": dmy, "mdy_parseable_rows": mdy,
            "ambiguous_rows": ambiguous, "selection_method": "Prefer the convention that parses more rows; DMY wins ties.",
            "ambiguous_tie": bool(dmy == mdy and ambiguous)}


def infer_clock_encoding(connection: Any, path: Path, source: dict[str, str]) -> str:
    if "clock" not in source:
        return "embedded_or_date_only"
    if "minute" in source:
        return "hour_with_separate_minute"
    value = text_value(source["clock"])
    compact = connection.execute(f"""
        SELECT COUNT(*) FILTER (WHERE regexp_full_match({value}, '[0-9]+(\\.0+)?')
          AND (TRY_CAST({value} AS DOUBLE) > 24 OR regexp_matches({value}, '^[0-9]{{3,4}}(\\.0+)?$')))
        FROM read_parquet(?)
    """, [str(path)]).fetchone()[0]
    return "HHMM" if compact or source["clock_kind"] == "time" else "hour_number"


def clock_expression(value: str, encoding: str, minute: str | None) -> tuple[str, str]:
    number = f"TRY_CAST({value} AS INTEGER)"
    whole = f"regexp_full_match({value}, '[0-9]+(\\.0+)?')"
    rollover_numeric = 2400 if encoding == "HHMM" else 24
    midnight = f"(({whole} AND {number} = {rollover_numeric}) OR regexp_full_match({value}, '24:00(:00(\\.0+)?)?'))"
    if encoding == "HHMM":
        numeric_clock = f"CASE WHEN {whole} AND {number} BETWEEN 0 AND 2359 AND {number} % 100 < 60 THEN make_time({number} // 100, {number} % 100, 0) END"
    else:
        numeric_clock = f"CASE WHEN {whole} AND {number} BETWEEN 0 AND 23 THEN make_time({number}, 0, 0) END"
    clock = f"CASE WHEN {midnight} THEN TIME '00:00' ELSE COALESCE({numeric_clock}, TRY_CAST({value} AS TIME)) END"
    if minute is not None:
        minute_number = f"TRY_CAST({minute} AS INTEGER)"
        valid_minute = f"regexp_full_match({minute}, '[0-9]+(\\.0+)?') AND {minute_number} BETWEEN 0 AND 59"
        clock = f"CASE WHEN {valid_minute} AND (NOT {midnight} OR {minute_number} = 0) THEN ({clock}) + {minute_number} * INTERVAL '1 minute' END"
    return clock, f"CASE WHEN {midnight} THEN INTERVAL '1 day' ELSE INTERVAL '0 days' END"


def timestamp_expression(source: dict[str, str], order: str, encoding: str) -> tuple[str, str]:
    values = [text_value(name) for role, name in source.items() if role != "clock_kind"]
    missing = " OR ".join(f"{value} IS NULL" for value in values)
    if "timestamp" in source:
        return parsed_date(text_value(source["timestamp"]), order, True), missing
    date = f"CAST({parsed_date(text_value(source['date']), order, False)} AS DATE)"
    if "clock" not in source:
        return f"CAST({date} AS TIMESTAMP)", missing
    minute = text_value(source["minute"]) if "minute" in source else None
    clock, rollover = clock_expression(text_value(source["clock"]), encoding, minute)
    return f"({date} + ({clock}) + ({rollover}))", missing


def iso(value: datetime | None) -> str | None:
    return value.isoformat(sep=" ") if value is not None else None


def microseconds(delta: timedelta) -> int:
    return (delta.days * 86400 + delta.seconds) * MICROSECONDS_PER_SECOND + delta.microseconds


def interval_label(duration: int) -> str:
    seconds = duration / MICROSECONDS_PER_SECOND
    for unit, length in (("day", 86400), ("hour", 3600), ("minute", 60), ("second", 1)):
        if seconds >= length and seconds % length == 0:
            count = int(seconds / length)
            return f"{count} {unit}{'s' if count != 1 else ''}"
    return f"{seconds:g} seconds"


def read_interval_runs(connection: Any) -> list[dict[str, Any]]:
    """Compress every positive chronological interval into runs of equal duration."""
    cursor = connection.execute("SELECT DISTINCT ts FROM temporal_records WHERE ts IS NOT NULL ORDER BY ts")
    runs = []
    previous = None
    while batch := cursor.fetchmany(50_000):
        for (timestamp,) in batch:
            if previous is not None:
                duration = microseconds(timestamp - previous)
                if runs and runs[-1]["duration"] == duration:
                    runs[-1]["end"] = timestamp
                    runs[-1]["count"] += 1
                else:
                    runs.append({"start": previous, "end": timestamp, "duration": duration, "count": 1})
            previous = timestamp
    return runs


def identify_periods(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Start a new regime when a different interval repeats consecutively."""
    if not runs:
        return []
    sustained = [run for run in runs if run["count"] >= MIN_REGIME_INTERVALS]
    if sustained:
        expected = sustained[0]["duration"]
        confidence = "repeated_intervals"
    else:
        frequencies = Counter()
        for run in runs:
            frequencies[run["duration"]] += run["count"]
        expected = min(frequencies, key=lambda value: (-frequencies[value], value))
        confidence = "limited_evidence"
    periods = [{"start": runs[0]["start"], "end": runs[0]["start"], "expected": expected,
                "confidence": confidence, "runs": []}]
    for run in runs:
        if run["count"] >= MIN_REGIME_INTERVALS and run["duration"] != expected:
            expected = run["duration"]
            # The previous sample belongs to the old period. New periods begin
            # at the first observation taken at the new cadence.
            periods.append({"start": run["start"] + timedelta(microseconds=expected),
                            "end": run["end"], "expected": expected,
                            "confidence": "repeated_intervals", "runs": []})
        period = periods[-1]
        period["runs"].append(run)
        period["end"] = run["end"]
    return periods


def missing_range(start: datetime, interval: timedelta, first: int, last: int) -> dict[str, Any]:
    return {"start_time": iso(start + interval * first), "end_time": iso(start + interval * last), "missing_count": last - first + 1}


def summarize_period(observations: Any, period: dict[str, Any], number: int) -> dict[str, Any]:
    start, end, expected = period["start"], period["end"], period["expected"]
    interval = timedelta(microseconds=expected)
    expected_count = microseconds(end - start) // expected + 1
    result = {"period": number, "start_time": iso(start), "end_time": iso(end),
              "recording_interval": interval_label(expected), "interval_minutes": expected / 60_000_000,
              "interval_seconds": expected / MICROSECONDS_PER_SECOND, "frequency_evidence": period["confidence"],
              "expected_observations": expected_count, "actual_observations": 0, "recorded_rows": 0,
              "duplicate_rows": 0, "missing_timestamp_ranges": [], "irregular_intervals": [], "recording_time_shifts": []}
    for run in period["runs"]:
        if run["duration"] != expected:
            result["irregular_intervals"].append({"from": iso(run["start"]), "to": iso(run["end"]),
                "actual_interval": interval_label(run["duration"]), "actual_interval_seconds": run["duration"] / MICROSECONDS_PER_SECOND,
                "interval_count": run["count"], "kind": "longer_than_expected" if run["duration"] > expected else "shorter_than_expected"})
    previous_index = -1
    aligned = 0
    last_shift = None
    previous = None
    for timestamp, count in observations:
        result["actual_observations"] += 1
        result["recorded_rows"] += count
        result["duplicate_rows"] += count - 1
        index, offset = divmod(microseconds(timestamp - start), expected)
        if offset:
            offset_seconds = offset / MICROSECONDS_PER_SECOND
            if last_shift and last_shift["offset_seconds"] == offset_seconds and microseconds(timestamp - previous) <= expected:
                last_shift["end_time"] = iso(timestamp)
                last_shift["observations"] += 1
            else:
                last_shift = {"start_time": iso(timestamp), "end_time": iso(timestamp),
                              "offset_seconds": offset_seconds, "offset_minutes": offset_seconds / 60, "observations": 1}
                result["recording_time_shifts"].append(last_shift)
        else:
            last_shift = None
            aligned += 1
            if index > previous_index + 1:
                result["missing_timestamp_ranges"].append(missing_range(start, interval, previous_index + 1, index - 1))
            previous_index = index
        previous = timestamp
    if previous_index < expected_count - 1:
        result["missing_timestamp_ranges"].append(missing_range(start, interval, previous_index + 1, expected_count - 1))
    missing = expected_count - aligned
    result.update({"aligned_observations": aligned, "off_grid_observations": result["actual_observations"] - aligned,
                   "missing_observations": missing, "missing_percentage": percentage(missing, expected_count),
                   "observation_count_shortfall": max(0, expected_count - result["actual_observations"]),
                   "irregular_interval_count": sum(run["interval_count"] for run in result["irregular_intervals"]),
                   "frequency_evidence_intervals": sum(run["count"] for run in period["runs"] if run["duration"] == expected)})
    comments = [f"{missing} expected timestamp(s) missing from the recording grid." if missing else "No missing intervals."]
    irregular = result["irregular_interval_count"]
    comments.append(f"{irregular} irregular interval(s) detected." if irregular else "No irregular intervals.")
    if result["off_grid_observations"]:
        comments.append(f"{result['off_grid_observations']} observation(s) are off the expected recording grid.")
    result["comment"] = " ".join(comments)
    return result


def summarize_periods(connection: Any, periods: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not periods:
        return []
    cursor = connection.execute("""
        SELECT ts, COUNT(*) FROM temporal_records WHERE ts IS NOT NULL GROUP BY ts ORDER BY ts
    """)

    def observations():
        while batch := cursor.fetchmany(50_000):
            yield from batch

    ends = [period["end"] for period in periods]
    return [summarize_period(group, periods[index], index + 1)
            for index, group in groupby(observations(), key=lambda row: bisect_left(ends, row[0]))]


def timestamp_issue_ranges(connection: Any) -> dict[str, list[dict[str, int]]]:
    """Identify contiguous prepared-data row ranges with missing or invalid timestamps."""
    ranges = {"missing_component_row_ranges": [], "invalid_timestamp_row_ranges": []}
    rows = connection.execute("""
        WITH issues AS (
            SELECT source_row, CASE WHEN missing_component THEN 'missing_component_row_ranges'
                                   ELSE 'invalid_timestamp_row_ranges' END AS issue
            FROM temporal_records WHERE missing_component OR ts IS NULL
        ), grouped AS (
            SELECT source_row, issue, source_row - ROW_NUMBER() OVER (PARTITION BY issue ORDER BY source_row) AS group_id
            FROM issues
        )
        SELECT issue, MIN(source_row), MAX(source_row), COUNT(*) FROM grouped
        GROUP BY issue, group_id ORDER BY MIN(source_row)
    """).fetchall()
    for issue, first, last, count in rows:
        ranges[issue].append({"start_row": first, "end_row": last, "count": count})
    return ranges


def missing_temporal_values(connection: Any, path: Path, source: dict[str, str]) -> list[dict[str, Any]]:
    names = [name for role, name in source.items() if role != "clock_kind"]
    expressions = [f"COUNT(*) FILTER (WHERE {text_value(name)} IS NULL)" for name in names]
    counts = connection.execute(f"SELECT {', '.join(expressions)} FROM read_parquet(?)", [str(path)]).fetchone()
    return [{"column": name, "missing_values": count} for name, count in zip(names, counts)]


def plot_intervals(runs: list[dict[str, Any]], periods: list[dict[str, Any]], path: Path) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    from matplotlib.collections import LineCollection

    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(11, 4.8))
    if runs:
        segments = [[(mdates.date2num(run["start"]), run["duration"] / 60_000_000),
                     (mdates.date2num(run["end"]), run["duration"] / 60_000_000)] for run in runs]
        ax.add_collection(LineCollection(segments, colors="#497E9E", linewidths=0.9, alpha=0.6, label="Observed intervals"))
        for i, period in enumerate(periods):
            ax.plot([period["start"], period["end"]], [period["expected"] / 60_000_000] * 2,
                    color="#A34A12", linewidth=2.4, label="Inferred recording frequency" if i == 0 else None)
        ax.autoscale_view()
        ax.set_yscale("log")
        ax.xaxis_date()
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax.xaxis.get_major_locator()))
        ax.legend(loc="best")
    else:
        ax.text(0.5, 0.5, "Insufficient timestamps to calculate intervals", ha="center", transform=ax.transAxes)
    ax.set(title="Recording intervals over time", xlabel="Date / time", ylabel="Interval (minutes, logarithmic scale)")
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    try:
        fig.savefig(path, dpi=150)
    finally:
        plt.close(fig)
    return str(path)


def analyze_series(connection: Any, parquet_path: Path, source: dict[str, str], total_rows: int, plot_path: Path | None = None) -> dict[str, Any]:
    connection.execute("SET TimeZone = 'UTC'")
    date_format = infer_date_order(connection, parquet_path, source)
    clock_encoding = infer_clock_encoding(connection, parquet_path, source)
    expression, missing = timestamp_expression(source, date_format["selected_order"], clock_encoding)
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
    issue_ranges = timestamp_issue_ranges(connection)
    missing_values = missing_temporal_values(connection, parquet_path, source)
    runs = read_interval_runs(connection)
    periods = identify_periods(runs)
    summaries = summarize_periods(connection, periods)
    transitions = []
    for previous, current in zip(periods, periods[1:]):
        transitions.append({"previous_period_end": iso(previous["end"]), "new_period_start": iso(current["start"]),
                            "from_interval": interval_label(previous["expected"]), "to_interval": interval_label(current["expected"]),
                            "transition_gap_seconds": microseconds(current["start"] - previous["end"]) / MICROSECONDS_PER_SECOND})
    largest = max(runs, key=lambda run: run["duration"], default=None)
    result = {"source_columns": {role: name for role, name in source.items() if role != "clock_kind"},
              "date_format": date_format, "clock_encoding": clock_encoding, "total_rows": total_rows,
              "valid_timestamp_rows": valid, "missing_component_rows": missing_count, "invalid_timestamp_rows": invalid,
              "missing_temporal_values": missing_values, **issue_ranges,
              "distinct_timestamps": distinct, "duplicate_timestamp_rows": valid - distinct, "out_of_order_rows": out_of_order,
              "start_time": iso(start), "end_time": iso(end), "sampling_period_count": len(summaries),
              "sampling_periods": summaries, "frequency_transitions": transitions,
              "total_expected_observations": sum(item["expected_observations"] for item in summaries) if summaries else None,
              "total_missing_observations": sum(item["missing_observations"] for item in summaries) if summaries else None,
              "total_off_grid_observations": sum(item["off_grid_observations"] for item in summaries) if summaries else None,
              "largest_gap": {"from": iso(largest["start"]), "to": iso(largest["start"] + timedelta(microseconds=largest["duration"])),
                              "interval": interval_label(largest["duration"])} if largest else None}
    if distinct >= 2 and sum(item["actual_observations"] for item in summaries) != distinct:
        raise RuntimeError("Sampling-period observation counts did not reconcile.")
    if not periods:
        result["note"] = "At least two distinct timestamps are required to infer recording frequency."
    comments = [f"{missing_count} row(s) have missing date/time values." if missing_count else "No missing date/time values."]
    comments.append(f"{invalid} invalid timestamp row(s)." if invalid else "No invalid timestamps.")
    if periods:
        missing_intervals = result["total_missing_observations"]
        comments.append(f"{missing_intervals} expected timestamp(s) missing across all periods." if missing_intervals else "No missing intervals.")
        comments.append(f"{len(transitions)} recording frequency change(s) detected." if transitions else "No recording frequency changes.")
        irregular = sum(item["irregular_interval_count"] for item in summaries)
        comments.append(f"{irregular} irregular interval(s) detected." if irregular else "No irregular intervals.")
    else:
        comments.append("Missing intervals and frequency changes cannot be determined without an inferred interval.")
    result["comment"] = " ".join(comments)
    if plot_path is not None:
        result["recording_interval_plot"] = plot_intervals(runs, periods, plot_path)
    return result


def profile_time_series(connection: Any, parquet_path: Path, columns: dict[str, Any], decisions: dict[str, Any], total_rows: int, output_dir: Path | None = None) -> dict[str, Any]:
    sources, warnings = timestamp_sources(columns, decisions)
    return {"date_format_policy": "Select the better-parsing DMY or MDY convention per temporal source; ISO and 24:00 rollover supported.",
            "period_policy": "Two consecutive equal intervals establish a recording period; isolated deviations are reported within that period. Frequencies are inferred, not confirmed collection schedules.",
            "observation_policy": "Actual observations are distinct valid timestamps. Each period has an independent expected grid anchored at its first observation. Missing observations count absent grid slots; off-grid measurements and count shortfall are reported separately.",
            "warnings": warnings,
            "series": [analyze_series(connection, parquet_path, source, total_rows,
                                      output_dir / "plots" / f"series_{i}_intervals.png" if output_dir else None)
                       for i, source in enumerate(sources, 1)]}
