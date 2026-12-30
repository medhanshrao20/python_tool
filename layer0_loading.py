#!/usr/bin/env python3
"""Layer 0 data loader: preserve an original, convert records to Parquet,
and save a reconciliation manifest. This module does not clean or analyze data.

Local demo (active):
  python layer0_loading.py FILE
  python layer0_loading.py --help

AWS implementation is retained below for future use.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
# AWS related code: reads S3 configuration from environment variables.
# import os
import re
# Local-file related code: copies original files to local storage.
import shutil
import sqlite3
import sys
# AWS related code: temporary files for S3 read-back and Parquet upload.
# import tempfile
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
# AWS related code: loads the AWS configuration from .env.
# from dotenv import load_dotenv
from typing import Any, Iterable, Iterator
from urllib.parse import quote

# AWS related code: load the S3 bucket and region settings.
# load_dotenv(Path(__file__).with_name(".env"))


def require(module: str, package: str | None = None) -> Any:
    try:
        return __import__(module, fromlist=["*"])
    except ImportError as exc:
        raise RuntimeError(f"This format requires '{package or module}'. Install it with: pip install {package or module}") from exc


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> tuple[int, str]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            size += len(chunk)
            digest.update(chunk)
    return size, digest.hexdigest()


def sha256_stream(stream: Any) -> tuple[int, str]:
    digest, size = hashlib.sha256(), 0
    while chunk := stream.read(8 * 1024 * 1024):
        size += len(chunk)
        digest.update(chunk)
    return size, digest.hexdigest()


def jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if hasattr(value, "isoformat"):
        return value.isoformat()
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    return str(value)


def clean_names(names: Iterable[Any]) -> list[str]:
    result: list[str] = []
    used: set[str] = set()
    for i, name in enumerate(names, 1):
        base = str(name).strip() or f"column_{i}"
        base = re.sub(r"[\x00-\x1f]", "_", base)
        candidate, suffix = base, 2
        while candidate in used:
            candidate = f"{base}_{suffix}"
            suffix += 1
        used.add(candidate)
        result.append(candidate)
    return result


def detect_delimiter(path: Path, encoding: str, explicit: str | None) -> str:
    if explicit:
        return explicit.encode("unicode_escape").decode("unicode_escape")
    with path.open("r", encoding=encoding, errors="replace", newline="") as stream:
        sample = stream.read(65536)
    try:
        return csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except csv.Error:
        return ","


def text_rows(path: Path, args: argparse.Namespace) -> tuple[list[str], Iterator[dict[str, Any]]]:
    stream = path.open("r", encoding=args.encoding, errors="replace", newline="")
    for _ in range(args.skip_rows):
        next(stream, None)
    if args.widths:
        widths = [int(x) for x in args.widths.split(",")]
        if not widths or any(w <= 0 for w in widths):
            stream.close()
            raise ValueError("--widths must be positive comma-separated character widths")
        names = clean_names(args.column_names.split(",") if args.column_names else
                            [f"column_{i}" for i in range(1, len(widths) + 1)])
        if len(names) != len(widths):
            stream.close()
            raise ValueError("The number of --column-names must match --widths")
        def fixed() -> Iterator[dict[str, Any]]:
            try:
                for line in stream:
                    offset, row = 0, []
                    for width in widths:
                        row.append(line[offset:offset + width].rstrip(chr(13) + chr(10)).strip())
                        offset += width
                    yield dict(zip(names, row))
            finally:
                stream.close()
        return names, fixed()

    delimiter = detect_delimiter(path, args.encoding, args.delimiter)
    stream.close()
    stream = path.open("r", encoding=args.encoding, errors="replace", newline="")
    for _ in range(args.skip_rows):
        next(stream, None)
    reader = csv.reader(stream, delimiter=delimiter)
    first = next(reader, [])

    if args.header:
        names = clean_names(first)
        def delimited() -> Iterator[dict[str, Any]]:
            try:
                for row in reader:
                    yield _row_dict(names, row)
            finally:
                stream.close()
        return names, delimited()

    names = clean_names(args.column_names.split(",") if args.column_names else
                        [f"column_{i}" for i in range(1, len(first) + 1)])
    def no_header() -> Iterator[dict[str, Any]]:
        try:
            if first:
                yield _row_dict(names, first)
            for row in reader:
                yield _row_dict(names, row)
        finally:
            stream.close()
    return names, no_header()


def _row_dict(names: list[str], values: list[Any]) -> dict[str, Any]:
    result = {names[i]: jsonable(values[i]) if i < len(values) else None for i in range(len(names))}
    if len(values) > len(names):
        result["_extra_values"] = jsonable(values[len(names):])
    return result


def records_for(path: Path, args: argparse.Namespace) -> tuple[list[str], Iterator[dict[str, Any]], dict[str, Any]]:
    ext = path.suffix.lower()
    meta: dict[str, Any] = {"format": ext or "unknown"}
    if ext in {".csv", ".txt", ".dat"}:
        names, rows = text_rows(path, args)
        meta["delimiter"] = "fixed-width" if args.widths else (args.delimiter or "detected")
        if args.skip_rows and not args.widths:
            from unit_metadata import unit_row_evidence
            with path.open("r", encoding=args.encoding, errors="replace", newline="") as stream:
                reader = csv.reader(stream, delimiter=detect_delimiter(path, args.encoding, args.delimiter))
                declared = {}
                for _ in range(args.skip_rows):
                    line = next(reader, [])
                    if len(line) == len(names):
                        for name, evidence in unit_row_evidence(names, line, "skipped_unit_header_row").items():
                            declared.setdefault(name, []).extend(evidence)
                if declared:
                    meta["declared_units"] = declared
        return names, rows, meta

    if ext == ".xlsx":
        ox = require("openpyxl")
        workbook = ox.load_workbook(path, read_only=True, data_only=True)
        sheets = workbook.sheetnames
        if args.sheet and args.sheet not in sheets:
            workbook.close()
            raise ValueError(f"Sheet {args.sheet!r} not found. Available sheets: {sheets}")
        selected = [args.sheet] if args.sheet else sheets
        meta["sheets"] = selected
        def xlsx_rows() -> Iterator[dict[str, Any]]:
            try:
                for sheet in selected:
                    ws = workbook[sheet]
                    it = ws.iter_rows(values_only=True)
                    header = next(it, ())
                    cols = clean_names(header)
                    for values in it:
                        row = _row_dict(cols, list(values))
                        row["_source_sheet"] = sheet
                        yield row
            finally:
                workbook.close()
        return [], xlsx_rows(), meta

    if ext == ".xls":
        xlrd = require("xlrd")
        book = xlrd.open_workbook(str(path), on_demand=True)
        sheets = [args.sheet] if args.sheet else book.sheet_names()
        meta["sheets"] = sheets
        def xls_rows() -> Iterator[dict[str, Any]]:
            try:
                for name in sheets:
                    sh = book.sheet_by_name(name)
                    cols = clean_names(sh.row_values(0)) if sh.nrows else []
                    for rid in range(1, sh.nrows):
                        row = _row_dict(cols, sh.row_values(rid))
                        row["_source_sheet"] = name
                        yield row
            finally:
                book.release_resources()
        return [], xls_rows(), meta

    if ext == ".parquet":
        pa = require("pyarrow")
        pq = require("pyarrow.parquet")
        parquet = pq.ParquetFile(path)
        names = parquet.schema_arrow.names
        # Preserve explicit source Parquet units before writing the all-string prepared schema.
        declared = {}
        for field in parquet.schema_arrow:
            for key in (b"unit", b"units"):
                if field.metadata and key in field.metadata:
                    declared.setdefault(field.name, []).append({"value": field.metadata[key].decode("utf-8", errors="replace"), "origin": "parquet_field_metadata"})
        schema_metadata = parquet.schema_arrow.metadata or {}
        if b"units" in schema_metadata:
            try:
                units = json.loads(schema_metadata[b"units"])
                if isinstance(units, dict):
                    for name, unit in units.items():
                        if name in names and isinstance(unit, str):
                            declared.setdefault(name, []).append({"value": unit, "origin": "parquet_schema_metadata"})
            except (ValueError, UnicodeDecodeError):
                pass
        if declared:
            meta["declared_units"] = declared
        def parquet_rows() -> Iterator[dict[str, Any]]:
            for batch in parquet.iter_batches(batch_size=args.batch_size):
                cols = batch.to_pydict()
                for i in range(batch.num_rows):
                    yield {k: jsonable(v[i]) for k, v in cols.items()}
        return names, parquet_rows(), meta

    if ext in {".db", ".sqlite", ".sqlite3"}:
        connection = sqlite3.connect(f"file:{quote(str(path.resolve()))}?mode=ro", uri=True)
        tables = [r[0] for r in connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name")]
        table = args.table or (tables[0] if len(tables) == 1 else None)
        if not table or table not in tables:
            connection.close()
            raise ValueError(f"Choose a table with --table. Available tables: {tables}")
        quoted = '"' + table.replace('"', '""') + '"'
        names = [r[1] for r in connection.execute(f"PRAGMA table_info({quoted})")]
        meta["tables"] = tables
        meta["selected_table"] = table
        def sql_rows() -> Iterator[dict[str, Any]]:
            cursor = connection.execute(f"SELECT * FROM {quoted}")
            try:
                while batch := cursor.fetchmany(args.batch_size):
                    for values in batch:
                        yield _row_dict(names, values)
            finally:
                cursor.close()
                connection.close()
        return names, sql_rows(), meta

    if ext == ".json":
        # JSON arrays and JSON Lines are streamed with ijson. Top-level object arrays
        # can be selected using --record-path, e.g. data.items.item.
        ijson = require("ijson")
        prefix = args.record_path or "item"
        with path.open("rb") as stream:
            first = stream.read(1)
        if first == b"[":
            prefix = args.record_path or "item"
        def json_rows() -> Iterator[dict[str, Any]]:
            with path.open("rb") as stream:
                for value in ijson.items(stream, prefix):
                    yield value if isinstance(value, dict) else {"value": jsonable(value)}
        meta["record_path"] = prefix
        return [], json_rows(), meta

    if ext == ".xml":
        xml = require("defusedxml.ElementTree", "defusedxml")
        if not args.record_tag:
            raise ValueError("XML needs --record-tag to identify repeating record elements")
        tag = args.record_tag
        def xml_rows() -> Iterator[dict[str, Any]]:
            for _, element in xml.iterparse(path, events=("end",)):
                if element.tag.rsplit("}", 1)[-1] == tag:
                    row = {child.tag.rsplit("}", 1)[-1]: child.text for child in element}
                    if not row and element.text:
                        row = {"value": element.text}
                    yield row
                    element.clear()
        meta["record_tag"] = tag
        return [], xml_rows(), meta

    if ext == ".nc":
        xr = require("xarray")
        ds = xr.open_dataset(path, chunks=None)
        dim = args.dimension or (next(iter(ds.sizes), None))
        if not dim or dim not in ds.sizes:
            ds.close()
            raise ValueError("NetCDF requires a valid --dimension (time is usually appropriate)")
        meta["dimensions"] = dict(ds.sizes)
        meta["selected_dimension"] = dim
        names = list(ds.variables)
        declared = {}
        for name in names:
            unit = ds[name].attrs.get("units") or ds[name].encoding.get("units")
            if unit is not None:
                declared[name] = [{"value": str(unit), "origin": "netcdf_variable_metadata"}]
        if declared:
            meta["declared_units"] = declared
        def nc_rows() -> Iterator[dict[str, Any]]:
            try:
                for start in range(0, ds.sizes[dim], args.batch_size):
                    subset = ds.isel({dim: slice(start, start + args.batch_size)}).load()
                    for i in range(subset.sizes[dim]):
                        row = {"_index": start + i}
                        for name in names:
                            value = subset[name]
                            if dim in value.dims and value.ndim == 1:
                                item = value.isel({dim: i}).values
                                row[name] = jsonable(item.item() if hasattr(item, "item") else item)
                            elif value.ndim == 0:
                                item = value.values
                                row[name] = jsonable(item.item() if hasattr(item, "item") else item)
                        yield row
            finally:
                ds.close()
        return names, nc_rows(), meta

    raise ValueError(f"Unsupported extension {ext!r}. Supported: CSV/TXT/DAT, XLSX/XLS, JSON, XML, NC, Parquet, DB/SQLite.")


# AWS related code: uploads the original to S3 and checks the stored size.
# def upload_raw(client: Any, path: Path, bucket: str, key: str, digest: str, size: int) -> None:
#     from boto3.s3.transfer import TransferConfig
#     client.upload_file(
#         str(path), bucket, key,
#         ExtraArgs={"Metadata": {"source-sha256": digest, "source-size": str(size)}, "ServerSideEncryption": "AES256"},
#         Config=TransferConfig(multipart_threshold=64 * 1024 * 1024,
#                               multipart_chunksize=64 * 1024 * 1024, max_concurrency=4),
#     )
#     head = client.head_object(Bucket=bucket, Key=key)
#     if head["ContentLength"] != size:
#         raise RuntimeError(f"S3 object size mismatch: local={size}, S3={head['ContentLength']}")


# AWS related code: downloads the S3 original and verifies its size and SHA-256.
# def verify_s3_download(client: Any, bucket: str, key: str, expected_size: int, expected_sha: str, target: Path) -> None:
#     obj = client.get_object(Bucket=bucket, Key=key)
#     digest, size = hashlib.sha256(), 0
#     with target.open("wb") as out:
#         body = obj["Body"]
#         while chunk := body.read(8 * 1024 * 1024):
#             size += len(chunk)
#             digest.update(chunk)
#             out.write(chunk)
#     if size != expected_size or digest.hexdigest() != expected_sha:
#         raise RuntimeError(f"Read-back integrity mismatch (size {size}/{expected_size}; SHA-256 {digest.hexdigest()}/{expected_sha})")


# Local-file related code: preserve the original bytes in local storage.
def copy_raw_local(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if source == target:
        return
    temporary = target.with_name(f".{uuid.uuid4().hex}.tmp")
    try:
        shutil.copyfile(source, temporary)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


# Local-file related code: verify the stored original's size and SHA-256.
def verify_local_original(path: Path, expected_size: int, expected_sha: str) -> None:
    size, digest = sha256_file(path)
    if size != expected_size or digest != expected_sha:
        raise RuntimeError(
            f"Local integrity mismatch (size {size}/{expected_size}; "
            f"SHA-256 {digest}/{expected_sha})"
        )


def iter_batches(rows: Iterator[dict[str, Any]], seed_names: list[str], batch_size: int) -> Iterator[tuple[list[str], list[dict[str, Any]]]]:
    pending: list[dict[str, Any]] = []
    names = list(seed_names)
    for row in rows:
        row = {str(k): jsonable(v) for k, v in row.items()}
        # Keep original row content even when records have changing JSON/XML keys.
        for key in row:
            if key not in names and key != "_raw_record_json":
                names.append(key)
        row["_raw_record_json"] = json.dumps(row, ensure_ascii=False, separators=(",", ":"))
        pending.append(row)
        if len(pending) >= batch_size:
            yield names, pending
            pending = []
    if pending:
        yield names, pending


def update_record_digest(digest: Any, values: Iterable[Any]) -> None:
    """Hash an ordered record, preserving nulls, strings and field boundaries."""
    encoded = json.dumps(list(values), ensure_ascii=False, separators=(",", ":"))
    digest.update(encoded.encode("utf-8") + b"\n")


# AWS related code: coordinates S3 preservation, read-back verification, Parquet upload, and manifest upload.
# def run_aws(args: argparse.Namespace) -> dict[str, Any]:
#     boto3 = require("boto3")
#     pa = require("pyarrow")
#     pq = require("pyarrow.parquet")
#     source = args.file.resolve()
#     if not source.is_file():
#         raise FileNotFoundError(source)
#     bucket = args.bucket or os.getenv("LAYER0_S3_BUCKET")
#     if not bucket:
#         raise ValueError("Set LAYER0_S3_BUCKET or pass --bucket.")
#     region = args.region or os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION")
#     client = boto3.client("s3", region_name=region)
#     dataset_id = uuid.uuid4().hex
#     prefix = args.prefix.strip("/")
#     size, digest = sha256_file(source)
#     safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", source.name)
#     raw_key = f"{prefix}/raw/{digest[:2]}/{digest}/{safe_name}" if prefix else f"raw/{digest[:2]}/{digest}/{safe_name}"
#     base = f"{prefix}/prepared/{dataset_id}" if prefix else f"prepared/{dataset_id}"
#     manifest_key = f"{prefix}/manifests/{dataset_id}.json" if prefix else f"manifests/{dataset_id}.json"
#     report: dict[str, Any] = {
#         "dataset_id": dataset_id, "status": "started", "created_utc": datetime.now(timezone.utc).isoformat(),
#         "source": {"filename": source.name, "size_bytes": size, "sha256": digest},
#         "storage": {"bucket": bucket, "raw_key": raw_key, "prepared_prefix": base},
#         "counts": {"read": 0, "accepted": 0, "quarantined": 0, "intentionally_skipped": args.skip_rows},
#         "warnings": [], "parquet_objects": [],
#     }
#     with tempfile.TemporaryDirectory(prefix="layer0_") as work:
#         verified = Path(work) / safe_name
#         parquet_path = Path(work) / "part-00000.parquet"
#         try:
#             upload_raw(client, source, bucket, raw_key, digest, size)
#             verify_s3_download(client, bucket, raw_key, size, digest, verified)
#             seed, rows, meta = records_for(verified, args)
#             report["source"].update(meta)
#             writer = None
#             output_rows = 0
#             for names, batch in iter_batches(iter(rows), seed, args.batch_size):
#                 # Store every source field as text to preserve lexical values. Full
#                 # decoded row JSON remains available in _raw_record_json.
#                 fields = clean_names(names + (["_raw_record_json"] if "_raw_record_json" not in names else []))
#                 arrays = []
#                 for name in fields:
#                     values = []
#                     for row in batch:
#                         value = row.get(name)
#                         if name == "_raw_record_json":
#                             value = row.get(name)
#                         values.append(None if value is None else json.dumps(value, ensure_ascii=False) if not isinstance(value, str) else value)
#                     arrays.append(pa.array(values, type=pa.string()))
#                 table = pa.Table.from_arrays(arrays, names=fields)
#                 if writer is None:
#                     output_names = fields
#                     writer = pq.ParquetWriter(parquet_path, table.schema, compression="zstd")
#                     report["schema"] = [{"name": n, "stored_type": "string"} for n in fields]
#                 else:
#                     # Keys first seen later remain intact in _raw_record_json.
#                     table = pa.Table.from_arrays(
#                         [pa.array([None if row.get(name) is None else
#                                    (json.dumps(row[name], ensure_ascii=False) if not isinstance(row[name], str) else row[name])
#                                    for row in batch], type=pa.string()) for name in output_names],
#                         names=output_names)
#                 writer.write_table(table)
#                 output_rows += len(batch)
#                 report["counts"]["read"] += len(batch)
#                 report["counts"]["accepted"] += len(batch)
#                 report.setdefault("batches", []).append(len(batch))
#             if writer:
#                 writer.close()
#                 part_key = f"{base}/part-00000.parquet"
#                 client.upload_file(str(parquet_path), bucket, part_key)
#                 report["parquet_objects"].append(part_key)
#                 report["counts"]["prepared_rows"] = output_rows
#                 report["counts"]["columns"] = len(report.get("schema", []))
#             else:
#                 report["counts"]["prepared_rows"] = 0
#                 report["counts"]["columns"] = 0
#                 report["warnings"].append("No data records found.")
#             if report["counts"]["read"] != report["counts"]["accepted"] + report["counts"]["quarantined"]:
#                 raise RuntimeError("Record accounting did not reconcile.")
#             report["status"] = "complete"
#         except Exception as exc:
#             report["status"] = "failed"
#             report["error"] = f"{type(exc).__name__}: {exc}"
#             raise
#         finally:
#             try:
#                 payload = json.dumps(report, ensure_ascii=False, indent=2).encode("utf-8")
#                 client.put_object(Bucket=bucket, Key=manifest_key, Body=payload,
#                                   ContentType="application/json")
#             except Exception as manifest_exc:
#                 report["manifest_error"] = str(manifest_exc)
#                 if report["status"] == "complete":
#                     report["status"] = "failed_manifest"
#     report["manifest_key"] = manifest_key
#     return report


# Local-file related code: run the complete Layer 0 demo using local storage.
def run_local(args: argparse.Namespace) -> dict[str, Any]:
    pa = require("pyarrow")
    pq = require("pyarrow.parquet")
    source = args.file.resolve()
    if not source.is_file():
        raise FileNotFoundError(source)

    storage_root = Path(__file__).resolve().parent / "original-datasets"
    dataset_id = uuid.uuid4().hex
    size, digest = sha256_file(source)
    safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", source.name)
    raw_key = f"raw/{digest[:2]}/{digest}/{safe_name}"
    base = f"layer0/prepared/{dataset_id}"
    manifest_key = f"layer0/manifests/{dataset_id}.json"
    original = storage_root / raw_key
    parquet_path = storage_root / base / "data.parquet"
    manifest_path = storage_root / manifest_key
    report: dict[str, Any] = {
        "dataset_id": dataset_id, "status": "started", "created_utc": datetime.now(timezone.utc).isoformat(),
        "source": {"filename": source.name, "size_bytes": size, "sha256": digest},
        "storage": {"root": str(storage_root), "raw_key": raw_key, "prepared_prefix": base},
        "counts": {"read": 0, "accepted": 0, "quarantined": 0, "intentionally_skipped": args.skip_rows},
        "warnings": [], "parquet_objects": [], "manifest_key": manifest_key,
    }

    storage_root.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        copy_raw_local(source, original)
        verify_local_original(original, size, digest)
        seed, rows, meta = records_for(original, args)
        report["source"].update(meta)
        # Local-file related code: calculate the Layer 1 baseline from parsed source records.
        record_digest = hashlib.sha256()
        writer = None
        try:
            for names, batch in iter_batches(iter(rows), seed, args.batch_size):
                # Preserve source fields as text and retain complete decoded row JSON.
                fields = clean_names(names + (["_raw_record_json"] if "_raw_record_json" not in names else []))
                if writer is None:
                    output_names = fields
                for row in batch:
                    update_record_digest(record_digest, (
                        None if row.get(name) is None else
                        (json.dumps(row[name], ensure_ascii=False) if not isinstance(row[name], str) else row[name])
                        for name in output_names
                    ))
                table = pa.Table.from_arrays(
                    [pa.array([None if row.get(name) is None else
                               (json.dumps(row[name], ensure_ascii=False) if not isinstance(row[name], str) else row[name])
                               for row in batch], type=pa.string()) for name in output_names],
                    names=output_names)
                if writer is None:
                    parquet_path.parent.mkdir(parents=True, exist_ok=True)
                    writer = pq.ParquetWriter(parquet_path, table.schema, compression="zstd")
                    report["schema"] = [{"name": n, "stored_type": "string"} for n in output_names]
                writer.write_table(table)
                report["counts"]["read"] += len(batch)
                report["counts"]["accepted"] += len(batch)
                report.setdefault("batches", []).append(len(batch))
        finally:
            if writer is not None:
                writer.close()

        if writer is not None:
            report["counts"]["prepared_rows"] = pq.read_metadata(parquet_path).num_rows
            report["counts"]["columns"] = len(report["schema"])
            report["parquet_objects"].append(f"{base}/data.parquet")
        else:
            # Local-file related code: preserve the schema even for an empty dataset.
            output_names = clean_names(seed + (["_raw_record_json"] if "_raw_record_json" not in seed else []))
            report["schema"] = [{"name": n, "stored_type": "string"} for n in output_names]
            parquet_path.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.Table.from_arrays([pa.array([], type=pa.string()) for _ in output_names], names=output_names), parquet_path, compression="zstd")
            report["parquet_objects"].append(f"{base}/data.parquet")
            report["counts"]["prepared_rows"] = 0
            report["counts"]["columns"] = len(output_names)
            report["warnings"].append("No data records found.")

        counts = report["counts"]
        if counts["read"] != counts["accepted"] + counts["quarantined"] or counts["prepared_rows"] != counts["accepted"]:
            raise RuntimeError("Record accounting did not reconcile.")
        report["integrity_baseline"] = {
            "version": 1,
            "record_count": counts["read"],
            "column_count": len(output_names),
            "column_names": output_names,
            "column_types": ["VARCHAR"] * len(output_names),
            "records_sha256": record_digest.hexdigest(),
        }
        # Local-file related code: persist deterministic unit evidence for later layers.
        from unit_metadata import create_metadata
        create_metadata(storage_root, dataset_id, parquet_path, output_names, report["source"])
        report["metadata_key"] = f"layer0/metadata/{dataset_id}.json"
        report["status"] = "complete"
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        try:
            manifest_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception as manifest_exc:
            report["manifest_error"] = str(manifest_exc)
            if report["status"] == "complete":
                report["status"] = "failed_manifest"
    return report


def build_parser() -> argparse.ArgumentParser:
    # AWS related code: S3 command-line description.
    # p = argparse.ArgumentParser(description="Preserve and integrity-check an original file in S3; stream records to Parquet.")
    # Local-file related code: local demo command-line description.
    p = argparse.ArgumentParser(description="Preserve and integrity-check an original file locally; stream records to Parquet.")
    p.add_argument("file", type=Path, help="Input file")
    # AWS related code: S3 destination arguments.
    # p.add_argument("--bucket", help="Private S3 bucket (or LAYER0_S3_BUCKET)")
    # p.add_argument("--region", help="AWS region (or AWS_REGION)")
    # p.add_argument("--prefix", default=os.getenv("LAYER0_S3_PREFIX", "layer0"), help="S3 key prefix")
    p.add_argument("--batch-size", type=int, default=50_000)
    p.add_argument("--encoding", default="utf-8-sig")
    p.add_argument("--delimiter", help=r"Delimited text separator, e.g. ',' ';' '\t' or '|'")
    p.add_argument("--skip-rows", type=int, default=0, help="Preamble lines before the text header/data")
    p.add_argument("--header", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--widths", help="Fixed-width character lengths, e.g. 8,10,6")
    p.add_argument("--column-names", help="Comma-separated names for no-header/fixed-width files")
    p.add_argument("--sheet", help="Excel sheet name; default reads all sheets")
    p.add_argument("--table", help="SQLite table name")
    p.add_argument("--record-path", help="JSON ijson item path (default: top-level array items)")
    p.add_argument("--record-tag", help="XML repeated record tag")
    p.add_argument("--dimension", help="NetCDF dimension to stream (default: first dimension)")
    return p


def main() -> int:
    args = build_parser().parse_args()
    if args.batch_size < 1 or args.skip_rows < 0:
        print("ERROR: --batch-size must be positive and --skip-rows cannot be negative.", file=sys.stderr)
        return 2
    try:
        # AWS related code: start the S3 workflow.
        # report = run_aws(args)
        # Local-file related code: start the local demo workflow.
        report = run_local(args)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report["status"] == "complete" else 1
    except Exception as exc:
        print(json.dumps({"status": "failed", "error": f"{type(exc).__name__}: {exc}"}, indent=2), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
