"""Local, persistent unit discovery and human confirmation. No LLM calls."""

from __future__ import annotations

import json
import math
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable


# Source spelling, physical dimension, canonical unit, common aliases.
UNIT_DEFINITIONS = [
    ("m/s", "speed", "m/s", ("mps", "ms-1", "m s^-1", "m.s-1", "meter/sec", "metres per second")),
    ("mph", "speed", "m/s", ("mi/h", "miles per hour")),
    ("km/h", "speed", "m/s", ("kph", "kmph", "km h-1", "kilometers per hour")),
    ("kn", "speed", "m/s", ("kt", "kts", "knots", "knot")),
    ("ft/s", "speed", "m/s", ("fps", "ft s-1")),
    ("°C", "temperature", "°C", ("C", "degC", "Celsius", "degrees Celsius")),
    ("°F", "temperature", "°C", ("F", "degF", "Fahrenheit", "degrees Fahrenheit")),
    ("K", "temperature", "°C", ("kelvin", "degK")),
    ("Pa", "pressure", "hPa", ("pascal", "pascals")),
    ("hPa", "pressure", "hPa", ("hectopascal", "hectopascals")),
    ("mbar", "pressure", "hPa", ("mb", "mbars", "millibar", "millibars")),
    ("kPa", "pressure", "hPa", ("kilopascal", "kilopascals")),
    ("bar", "pressure", "hPa", ("bars",)),
    ("mmHg", "pressure", "hPa", ("torr",)),
    ("inHg", "pressure", "hPa", ()),
    ("%", "ratio", "%", ("percent", "percentage", "pct", "%RH", "RH%")),
    ("1", "ratio", "1", ("unitless", "dimensionless", "fraction", "ratio", "kg/kg", "kg kg-1")),
    ("°", "angle", "°", ("deg", "degree", "degrees", "degrees true", "degree true", "degrees_north", "degrees_east", "degree_north", "degree_east")),
    ("rad", "angle", "°", ("radian", "radians")),
    ("mm", "length", "mm", ("millimeter", "millimeters", "millimetres")),
    ("cm", "length", "mm", ("centimeter", "centimeters", "centimetres")),
    ("m", "length", "mm", ("meter", "meters", "metres")),
    ("in", "length", "mm", ("inch", "inches")),
    ("ft", "length", "mm", ("foot", "feet")),
    ("W/m²", "irradiance", "W/m²", ("W/m2", "W m-2", "W m^-2")),
    ("kW/m²", "irradiance", "W/m²", ("kW/m2", "kW m-2")),
    ("Ly/day", "irradiance", "W/m²", ("Ly/d", "langley/day", "langleys/day")),
    ("MJ/m²/day", "irradiance", "W/m²", ("MJ/m2/day", "MJ m-2 day-1")),
    ("J/m²", "radiant_energy", "J/m²", ("J/m2", "J m-2")),
    ("MJ/m²", "radiant_energy", "J/m²", ("MJ/m2", "MJ m-2")),
    ("Wh/m²", "radiant_energy", "J/m²", ("Wh/m2",)),
    ("kWh/m²", "radiant_energy", "J/m²", ("kWh/m2",)),
    ("kg/m³", "density", "kg/m³", ("kg/m3", "kg m-3")),
    ("W", "power", "W", ("watt", "watts")),
    ("kW", "power", "W", ("kilowatt", "kilowatts")),
    ("MW", "power", "W", ("megawatt", "megawatts")),
    ("Wh", "energy", "Wh", ()),
    ("kWh", "energy", "Wh", ()),
    ("MWh", "energy", "Wh", ()),
    ("rpm", "rotation_rate", "rpm", ("r/min",)),
    ("mm/h", "precipitation_rate", "mm/h", ("mm/hr", "mm h-1")),
    ("in/h", "precipitation_rate", "mm/h", ("in/hr",)),
]


def unit_key(value: str) -> str:
    return re.sub(r"[\s^·*]", "", value.strip().casefold().replace("²", "2").replace("³", "3").replace("−", "-"))


UNITS = {unit_key(alias): (symbol, dimension, canonical) for symbol, dimension, canonical, aliases in UNIT_DEFINITIONS
         for alias in (symbol, *aliases)}


def recognize_unit(value: Any) -> tuple[str, str, str] | None:
    return UNITS.get(unit_key(str(value))) if value is not None else None


UNIT_TO_BASE = {
    "m/s": (1, 0), "mph": (0.44704, 0), "km/h": (1 / 3.6, 0), "kn": (1852 / 3600, 0), "ft/s": (0.3048, 0),
    "°C": (1, 0), "°F": (5 / 9, -32 * 5 / 9), "K": (1, -273.15),
    "Pa": (0.01, 0), "hPa": (1, 0), "mbar": (1, 0), "kPa": (10, 0), "bar": (1000, 0), "mmHg": (1.333223874, 0), "inHg": (33.8638866667, 0),
    "%": (0.01, 0), "1": (1, 0), "°": (1, 0), "rad": (180 / math.pi, 0),
    "mm": (0.001, 0), "cm": (0.01, 0), "m": (1, 0), "in": (0.0254, 0), "ft": (0.3048, 0),
    "W/m²": (1, 0), "kW/m²": (1000, 0), "Ly/day": (41840 / 86400, 0), "MJ/m²/day": (1e6 / 86400, 0),
    "J/m²": (1, 0), "MJ/m²": (1e6, 0), "Wh/m²": (3600, 0), "kWh/m²": (3.6e6, 0),
    "kg/m³": (1, 0), "W": (1, 0), "kW": (1000, 0), "MW": (1e6, 0),
    "Wh": (1, 0), "kWh": (1000, 0), "MWh": (1e6, 0), "rpm": (1, 0), "mm/h": (1, 0), "in/h": (25.4, 0),
}


def conversion_parameters(source_unit: str, canonical_unit: str) -> tuple[float, float]:
    """Return scale and offset for temporary canonical-unit calculations."""
    source = recognize_unit(source_unit)
    target = recognize_unit(canonical_unit)
    if not source or not target or source[1] != target[1]:
        raise ValueError(f"Incompatible units: {source_unit} and {canonical_unit}")
    scale, offset = UNIT_TO_BASE[source[0]]
    target_scale, target_offset = UNIT_TO_BASE[target[0]]
    return scale / target_scale, (offset - target_offset) / target_scale


def plain_name(name: str) -> str:
    name = re.sub(r"\([^)]*\)|\[[^]]*\]", " ", name)
    return " ".join(re.sub(r"[^a-z0-9]+", " ", name.casefold()).split())


def non_measurement(name: str) -> bool:
    base = plain_name(name)
    return (name in {"_raw_record_json", "_source_sheet", "_index", "_extra_values"} or bool(re.match(r"^(qc|flag|quality flag|quality code)( \d+)?$", base))
            or base in {"quality", "status", "date", "time", "timestamp", "datetime", "date time", "hour", "hours", "minute", "minutes",
                        "jul", "julian day", "day of year", "doy", "id", "identifier", "index", "serial", "serial number", "row number",
                        "record count", "station name", "stn name", "region", "cimis region", "unit", "units"}
            or base.endswith((" id", " units", " unit", " flag", " timestamp", " qc", " quality", " status"))
            or base.startswith(("unit ", "units ", "qc ")))


def measurement_parameter(name: str) -> str | None:
    base = plain_name(name)
    if non_measurement(name):
        return None
    if base == "speed" or re.search(r"\b(wind (speed|spd|velocity)|wspd|windspeed|gust)\b", base) or re.fullmatch(r"(?:u|v)\d+", base):
        return "wind_speed"
    if base == "direction" or re.search(r"\b(wind (dir|direction)|wdir|winddirection)\b", base):
        return "wind_direction"
    if re.search(r"\b(temp|temperature|dew point|dewpoint|t2m)\b", base):
        return "temperature"
    if re.search(r"\b(pressure|pres|barometric|barometer|sp)\b", base):
        return "pressure"
    if re.search(r"\b(humidity|hum|rh)\b", base):
        return "humidity"
    if re.search(r"\b(precip|precipitation|rain|rainfall|eto|evapotranspiration|evap)\b", base):
        return "water_depth"
    if re.search(r"\b(solar|sol rad|radiation|irradiance|ssrd)\b", base):
        return "solar_radiation"
    if re.search(r"\b(density)\b", base):
        return "density"
    if re.search(r"\b(turbulence|ti)\b", base):
        return "turbulence_intensity"
    if re.search(r"\b(height|elevation|altitude)\b", base):
        return "height"
    if re.search(r"\b(power)\b", base):
        return "power"
    if re.search(r"\b(energy)\b", base):
        return "energy"
    return None


PARAMETER_DIMENSIONS = {"wind_speed": {"speed"}, "wind_direction": {"angle"}, "temperature": {"temperature"},
    "pressure": {"pressure"}, "humidity": {"ratio"}, "water_depth": {"length", "precipitation_rate"},
    "solar_radiation": {"irradiance", "radiant_energy"}, "density": {"density"}, "turbulence_intensity": {"ratio"},
    "height": {"length"}, "power": {"power"}, "energy": {"energy"}}
PARAMETER_CANONICAL = {"wind_speed": "m/s", "wind_direction": "°", "temperature": "°C", "pressure": "hPa",
                      "humidity": "%", "density": "kg/m³", "turbulence_intensity": "1", "height": "m",
                      "power": "W", "energy": "Wh"}


def canonical_for(parameter: str | None, spec: tuple[str, str, str]) -> str:
    if parameter == "height":
        return "m"
    if parameter == "humidity":
        return "%"
    if parameter == "turbulence_intensity":
        return "1"
    return spec[2]


def compatible(parameter: str | None, spec: tuple[str, str, str]) -> bool:
    return parameter is None or spec[1] in PARAMETER_DIMENSIONS[parameter]


def header_units(name: str) -> list[str]:
    units = []
    for value in re.findall(r"\(([^()]*)\)|\[([^\[\]]*)\]", name):
        candidate = value[0] or value[1]
        if recognize_unit(candidate):
            units.append(candidate)
    # Suffixes must be separated from the measurement name by whitespace or an underscore.
    for match in re.finditer(r"[\s_]+", name):
        candidate = name[match.end():]
        if recognize_unit(candidate):
            units.append(candidate)
            break
        duplicate_suffix = re.sub(r"_\d+$", "", candidate)
        if duplicate_suffix != candidate and recognize_unit(duplicate_suffix):
            units.append(duplicate_suffix)
            break
    return units


def unit_row_evidence(names: list[str], values: Iterable[Any], origin: str) -> dict[str, list[dict[str, str]]]:
    pairs = list(zip(names, values))
    explicit_label = any(str(value).strip().casefold() in {"unit", "units"} for _, value in pairs)
    candidates = [(name, str(value)) for name, value in pairs
                  if (measurement_parameter(name) or (explicit_label and not non_measurement(name)))
                  and value is not None and str(value).strip() and str(value).strip().casefold() not in {"unit", "units"}]
    if not candidates:
        possible = [(name, str(value)) for name, value in pairs if not non_measurement(name) and value is not None and str(value).strip()]
        if len(possible) >= 2 and all(recognize_unit(value) for _, value in possible):
            candidates = possible
    if not explicit_label and any(re.fullmatch(r"[+-]?[0-9]+(?:\.[0-9]+)?", value.strip()) for _, value in candidates):
        return {}
    if not candidates or any(not recognize_unit(value) or not compatible(measurement_parameter(name), recognize_unit(value)) for name, value in candidates):
        return {}
    return {name: [{"value": value, "origin": origin}] for name, value in candidates}


def declared_evidence(mapping: dict[str, Any], name: str) -> list[dict[str, str]]:
    value = mapping.get(name, [])
    if isinstance(value, str):
        return [{"value": value, "origin": "source_metadata"}]
    return list(value)


def dedicated_unit_columns(names: list[str]) -> dict[str, str]:
    result = {}
    measurements = [name for name in names if measurement_parameter(name)]
    for unit_column in names:
        base = plain_name(unit_column)
        if base in {"unit", "units"} and len(measurements) == 1:
            result[unit_column] = measurements[0]
        elif base.endswith((" unit", " units")) or base.startswith(("unit ", "units ")):
            target = re.sub(r"^(?:unit|units) | (?:unit|units)$", "", base)
            matches = [name for name in names if name != unit_column and plain_name(name) == target]
            if len(matches) == 1:
                result[unit_column] = matches[0]
    return result


def parquet_unit_evidence(path: Path, names: list[str]) -> dict[str, list[dict[str, str]]]:
    import pyarrow.parquet as pq
    parquet = pq.ParquetFile(path)
    evidence: dict[str, list[dict[str, str]]] = {}
    for batch in parquet.iter_batches(batch_size=2):
        for row in batch.to_pylist():
            for name, items in unit_row_evidence(names, [row.get(name) for name in names], "unit_header_row").items():
                evidence.setdefault(name, []).extend(items)
        break
    pairs = dedicated_unit_columns(names)
    if pairs:
        seen = {name: set() for name in pairs}
        for batch in parquet.iter_batches(batch_size=50_000, columns=list(pairs)):
            for unit_column, target in pairs.items():
                for value in batch.column(batch.schema.get_field_index(unit_column)).to_pylist():
                    if value is None or not str(value).strip():
                        continue
                    text = str(value).strip()
                    spec = recognize_unit(text)
                    key = spec[0] if spec else text.casefold()
                    if key in seen[unit_column]:
                        continue
                    # Retain enough distinct evidence to establish a conflict without storing arbitrary data.
                    if len(seen[unit_column]) >= 20:
                        continue
                    seen[unit_column].add(key)
                    evidence.setdefault(target, []).append({"value": text, "origin": f"dedicated_unit_column:{unit_column}"})
    return evidence


def make_column_metadata(name: str, evidence: list[dict[str, str]]) -> dict[str, Any]:
    parameter = measurement_parameter(name)
    if non_measurement(name):
        return {"parameter": None, "source_unit": None, "canonical_unit": None, "identified_from": None,
                "status": "not_applicable", "required": False, "evidence": evidence}
    known = {spec[0]: spec for item in evidence if (spec := recognize_unit(item["value"]))}
    unsupported = any(not recognize_unit(item["value"]) for item in evidence)
    entry = {"parameter": parameter, "source_unit": None, "canonical_unit": PARAMETER_CANONICAL.get(parameter), "identified_from": None,
             "required": bool(parameter or evidence), "evidence": evidence, "status": "unresolved" if parameter else "pending_profile"}
    if len(known) == 1 and not unsupported:
        spec = next(iter(known.values()))
        if compatible(parameter, spec):
            entry.update(source_unit=spec[0], canonical_unit=canonical_for(parameter, spec), unit_dimension=spec[1],
                         identified_from=evidence[0]["origin"], status="identified", required=True)
        else:
            entry.update(status="conflict", required=True)
    elif evidence:
        entry.update(status="conflict" if len(known) > 1 else "unresolved", required=True)
    return entry


def metadata_path(storage_root: Path, dataset_id: str) -> Path:
    return storage_root / "layer0" / "metadata" / f"{dataset_id}.json"


def write_metadata(path: Path, metadata: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata["updated_utc"] = datetime.now(timezone.utc).isoformat()
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def create_metadata(storage_root: Path, dataset_id: str, parquet_path: Path, names: list[str], source: dict[str, Any]) -> dict[str, Any]:
    declared = source.get("declared_units", {})
    discovered = parquet_unit_evidence(parquet_path, names)
    columns = {}
    for name in names:
        evidence = declared_evidence(declared, name) + discovered.get(name, [])
        for unit in header_units(name):
            evidence.append({"value": unit, "origin": "column_name"})
        columns[name] = make_column_metadata(name, evidence)
    report = {"dataset_id": dataset_id, "metadata_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
              "status": "awaiting_layer1", "columns": columns}
    write_metadata(metadata_path(storage_root, dataset_id), report)
    return report


def update_profile_metadata(storage_root: Path, structural: dict[str, Any], manifest: dict[str, Any]) -> dict[str, Any]:
    dataset_id = structural["dataset_id"]
    path = metadata_path(storage_root, dataset_id)
    if path.is_file():
        report = json.loads(path.read_text(encoding="utf-8"))
    else:
        report = create_metadata(storage_root, dataset_id, Path(structural["parquet_file"]),
                                 structural["column_names"], manifest["source"])
    if report.get("dataset_id") != dataset_id or set(report["columns"]) != set(structural["column_names"]):
        raise ValueError("Unit metadata does not match the verified dataset schema.")
    for column in structural["columns"]:
        name = column["name"]
        entry = report["columns"][name]
        entry["stored_type"] = column["stored_type"]
        entry["inferred_type"] = column["inferred_type"]
        role = column["suggested_role"]
        if column["internal_column"] or role in {"identifier_candidate", "temporal_candidate", "boolean_flag_candidate"} or non_measurement(name):
            entry.update(required=False, status="not_applicable", source_unit=None, canonical_unit=None)
        elif entry["status"] in {"pending_profile", "unresolved"} and not entry["required"]:
            if "DOUBLE" in column["detected_type_counts"]:
                entry.update(required=True, status="unresolved")
            else:
                entry.update(required=False, status="not_applicable")
    if report["status"] != "confirmed":
        report["status"] = "awaiting_qc"
    write_metadata(path, report)
    return report


def resolve_metadata(storage_root: Path, structural: dict[str, Any], manifest: dict[str, Any], selected_columns: list[str],
                     validate: Callable[[list[dict[str, Any]]], dict[str, Any]], prompt: Callable[[str], str] = input) -> dict[str, Any]:
    """Confirm only QC measurement units, persisting drafts and individual decisions."""
    report = update_profile_metadata(storage_root, structural, manifest)
    path = metadata_path(storage_root, structural["dataset_id"])
    selected = set(selected_columns)
    report["qc_confirmation_scope"] = list(selected_columns)
    for name, entry in report["columns"].items():
        entry["qc_required"] = name in selected and entry["status"] != "not_applicable"
        if not entry["qc_required"]:
            continue
        if entry["status"] == "identified":
            entry.update(python_validation_status="passed", human_confirmation_status="not_required", llm_validation_status="not_required")
        if entry["status"] == "confirmed" and entry.get("identified_from") == "human_confirmation" and entry.get("llm_validation_status") != "accepted":
            entry.update(status="pending_llm_validation", python_validation_status="passed", human_confirmation_status="confirmed", llm_validation_status="pending")

    def save(status: str) -> None:
        report["status"] = status
        report["pending_columns"] = [name for name, entry in report["columns"].items()
            if entry.get("qc_required") and entry["status"] not in {"identified", "confirmed"}]
        write_metadata(path, report)

    while True:
        save("awaiting_human_input")
        for name, entry in report["columns"].items():
            if not entry.get("qc_required") or entry["status"] in {"identified", "confirmed", "pending_llm_validation"}:
                continue
            print(f"Unit required for {name}. Evidence: {entry['evidence'] or 'none'}. Type 'pause' to save and stop.")
            if entry.get("llm_validation_reason"):
                print(f"Previous unit rejected: {entry['llm_validation_reason']}")
            while True:
                try:
                    answer = prompt(f"{name} unit: ").strip()
                except (EOFError, KeyboardInterrupt):
                    answer = "pause"
                if answer.casefold() in {"pause", "quit", "exit"}:
                    save("awaiting_human_input")
                    return report
                if answer.casefold() in {"n/a", "not applicable"} and entry["parameter"] is None:
                    entry.update(required=False, qc_required=False, status="not_applicable", identified_from="human_confirmation")
                    break
                spec = recognize_unit(answer)
                if spec and compatible(entry["parameter"], spec):
                    entry.update(source_unit=spec[0], canonical_unit=canonical_for(entry["parameter"], spec), unit_dimension=spec[1],
                                 identified_from="human_confirmation", status="pending_llm_validation", python_validation_status="passed",
                                 human_confirmation_status="confirmed", llm_validation_status="pending")
                    entry["evidence"].append({"value": answer, "origin": "human_confirmation"})
                    break
                print("Unrecognized or incompatible unit. Enter a supported unit (e.g. m/s, mph, C, F, hPa, %, degrees, unitless), or pause.")
            save("awaiting_human_input")
        pending = [{"column": name, "parameter": entry["parameter"], "source_unit": entry["source_unit"],
                    "canonical_unit": entry["canonical_unit"], "unit_dimension": entry["unit_dimension"]}
                   for name, entry in report["columns"].items() if entry.get("qc_required") and entry["status"] == "pending_llm_validation"]
        if not pending:
            break
        save("awaiting_llm_validation")
        try:
            validation = validate(pending)
        except Exception as exc:
            report["unit_validation_error"] = f"{type(exc).__name__}: {exc}"
            save("awaiting_llm_validation")
            return report
        report.pop("unit_validation_error", None)
        report.setdefault("unit_validation_runs", []).append(validation)
        for decision in validation["decisions"]:
            entry = report["columns"][decision["column"]]
            entry["llm_validation_reason"] = decision["reason"]
            if decision["valid"]:
                entry.update(status="confirmed", llm_validation_status="accepted")
            else:
                entry.update(status="unresolved", llm_validation_status="rejected", source_unit=None)
        save("awaiting_human_input")
    report["status"] = "confirmed"
    report["pending_columns"] = []
    write_metadata(path, report)
    return report


def require_confirmed_metadata(storage_root: Path, dataset_id: str) -> dict[str, Any]:
    path = metadata_path(storage_root, dataset_id)
    if not path.is_file():
        raise ValueError(f"Unit metadata missing. Run python layer1_qc.py {dataset_id} to identify and confirm units.")
    report = json.loads(path.read_text(encoding="utf-8"))
    if report.get("dataset_id") != dataset_id or report.get("status") != "confirmed" or any(
        entry.get("qc_required") and entry.get("status") not in {"identified", "confirmed"} for entry in report.get("columns", {}).values()
    ):
        raise ValueError(f"Units are unresolved. Run python layer1_qc.py {dataset_id} to continue confirmation.")
    return report
