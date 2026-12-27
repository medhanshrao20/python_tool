"""Layer 1, stage 1: verify Layer 0's prepared Parquet before profiling."""

from __future__ import annotations

import argparse
import hashlib
import json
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
        # Reserve the Layer 1 profiling folder for the next stage.
        (storage_root / "layer1" / "profiling").mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError as exc:
        report["status"] = "failed"
        report["ready_for_profiling"] = False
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
        print("Verification passed. Dataset is ready for profiling.")
        return 0
    print("Verification failed. Profiling is blocked.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
