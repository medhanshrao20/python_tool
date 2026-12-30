"""Run the complete Layer 0 and Layer 1 pipeline with concise progress and timing."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


STAGES = [
    ("loading", "Data loading and preservation", "layer0_loading.py"),
    ("profiling", "Integrity verification and profiling", "layer1.py"),
    ("feature_selection", "LLM feature selection", "layer1_llm.py"),
    ("analysis", "Distribution and time-series analysis", "layer1_analysis.py"),
    ("quality_control", "Unit confirmation and measurement QC", "layer1_qc.py"),
    ("summary", "Consolidated quality reports", "layer1_summary.py"),
]


def elapsed_text(seconds: float) -> str:
    total = int(seconds)
    hours, remainder = divmod(total, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


class Progress:
    def __init__(self, started: float):
        self.started = started
        self.interactive = sys.stdout.isatty()
        self.width = 28
        self.last_length = 0

    def show(self, completed: int, label: str, *, heartbeat: bool = False, newline: bool = False) -> None:
        if heartbeat and not self.interactive:
            return
        total = len(STAGES)
        filled = round(self.width * completed / total)
        percent = round(100 * completed / total)
        indicator = ("|", "/", "-", "\\")[int(time.perf_counter() * 2) % 4] if heartbeat else " "
        line = f"[{('#' * filled).ljust(self.width, '-')}] {percent:3d}% ({completed}/{total}) {indicator} {label}  {elapsed_text(time.perf_counter() - self.started)}"
        if self.interactive:
            print("\r" + line.ljust(self.last_length), end="\n" if newline else "", flush=True)
            self.last_length = 0 if newline else len(line)
        else:
            print(line, flush=True)


def read_report(path: Path) -> dict[str, Any] | None:
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
        return result if isinstance(result, dict) else None
    except (OSError, ValueError):
        return None


def write_run(path: Path, report: dict[str, Any]) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def manifest_file(root: Path, dataset_id: str) -> Path:
    if not re.fullmatch(r"[0-9a-fA-F]{32}", dataset_id):
        raise ValueError("Expected a 32-character Layer 0 dataset ID.")
    current = root / "layer0" / "manifests" / f"{dataset_id}.json"
    return current if current.is_file() else root / "manifests" / f"{dataset_id}.json"


def dataset_from_loader(log: Path) -> str:
    text = log.read_text(encoding="utf-8", errors="replace")
    decoder = json.JSONDecoder()
    for match in re.finditer(r"(?m)^\s*\{", text):
        try:
            report, _ = decoder.raw_decode(text[match.end() - 1:])
        except ValueError:
            continue
        if isinstance(report, dict) and report.get("status") == "complete" and report.get("dataset_id"):
            return report["dataset_id"]
    raise RuntimeError("Layer 0 did not return a completed dataset ID.")


def stage_complete(root: Path, dataset_id: str, stage: str, args: argparse.Namespace) -> bool:
    folder = root / "layer1" / "profiling" / dataset_id

    def ready(path: Path, status: str = "complete") -> bool:
        result = read_report(path)
        return bool(result and result.get("dataset_id") == dataset_id and result.get("status") == status)

    if stage == "loading":
        manifest = read_report(manifest_file(root, dataset_id))
        return bool(manifest and manifest.get("dataset_id") == dataset_id and manifest.get("status") == "complete"
                    and manifest.get("parquet_objects") and all((root / path).is_file() for path in manifest["parquet_objects"]))
    if stage == "profiling":
        return (ready(root / "layer1" / "integrity" / f"{dataset_id}.json", "passed")
                and all(ready(folder / name) for name in ("structural.json", "completeness.json", "statistical.json"))
                and (root / "layer0" / "metadata" / f"{dataset_id}.json").is_file())
    if stage == "feature_selection":
        return ready(folder / "feature_selection.json")
    if stage == "analysis":
        return (ready(folder / "distribution" / "distribution.json") and ready(folder / "time_series" / "time_series.json")
                and (args.skip_llm_interpretation or ready(folder / "time_series" / "interpretation.json")))
    if stage == "quality_control":
        return (ready(folder / "quality_control.json") and ready(root / "layer0" / "metadata" / f"{dataset_id}.json", "confirmed")
                and all((folder / "quality_control" / file).is_file() for file in ("issue_records.jsonl", "rolling_metrics.jsonl")))
    summary = read_report(folder / "summary.json")
    return bool(summary and summary.get("dataset_id") == dataset_id and summary.get("status") == "complete"
                and all(summary.get("output_status", {}).get(format) == "complete" and (folder / f"summary.{format}").is_file() for format in ("json", "html", "docx")))


def command_for(project: Path, script: str, dataset_id: str | None, args: argparse.Namespace, loader_options: list[str]) -> list[str]:
    command = [sys.executable, "-u", str(project / script)]
    if script == "layer0_loading.py":
        command.extend([str(args.file), *loader_options])
    else:
        command.append(str(dataset_id))
    if script in {"layer0_loading.py", "layer1.py"} and args.batch_size is not None:
        command.extend(["--batch-size", str(args.batch_size)])
    if script == "layer1_analysis.py" and args.skip_llm_interpretation:
        command.append("--skip-llm-interpretation")
    if script == "layer1_qc.py":
        command.append("--quiet")
        for name in ("window_hours", "limits_file", "time_series_index", "min_baseline", "stuck_hours", "stuck_tolerance", "drift_threshold", "persistent_count"):
            value = getattr(args, name)
            if value is not None:
                command.extend(["--" + name.replace("_", "-"), str(value)])
    if script == "layer1_summary.py" and args.skip_summary_llm:
        command.append("--skip-llm")
    return command


def run_child(command: list[str], project: Path, log: Path, progress: Progress, completed: int, stage: str, label: str) -> int:
    environment = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    if stage == "quality_control":
        # This stage needs terminal access for the window and unit prompts.
        progress.show(completed, label, newline=True)
        log.write_text("QC interactive output is shown in the terminal. Detailed results are in quality_control.json.\n", encoding="utf-8")
        process = subprocess.Popen(command, cwd=project, env=environment)
        try:
            code = process.wait()
        except KeyboardInterrupt:
            process.terminate()
            process.wait()
            raise
        with log.open("a", encoding="utf-8") as stream:
            stream.write(f"QC exit code: {code}\n")
        return code
    progress.show(completed, label)
    with log.open("w", encoding="utf-8") as stream:
        process = subprocess.Popen(command, cwd=project, env=environment, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT)
        try:
            while True:
                try:
                    return process.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    progress.show(completed, label, heartbeat=True)
        except KeyboardInterrupt:
            process.terminate()
            process.wait()
            raise


def failure_detail(log: Path) -> str:
    if not log.is_file():
        return "See the stage log for details."
    with log.open("rb") as stream:
        stream.seek(max(0, log.stat().st_size - 65_536))
        text = stream.read().decode("utf-8", errors="replace")
    matches = re.findall(r'"(?:error|report_error)"\s*:\s*("(?:[^"\\]|\\.)*")', text)
    if matches:
        return str(json.loads(matches[-1]))[:350]
    lines = [line.strip() for line in text.splitlines() if line.strip() and re.search(r"error|failed|stopped|exception", line, re.I)]
    return lines[-1][:350] if lines else "See the stage log for details."


def run_pipeline(args: argparse.Namespace, loader_options: list[str], project: Path) -> int:
    root = project / "original-datasets"
    started = time.perf_counter()
    progress = Progress(started)
    run_id = uuid.uuid4().hex
    logs = root / "layer1" / "pipeline_runs" / run_id
    logs.mkdir(parents=True, exist_ok=True)
    record_path = logs / "run.json"
    dataset_id = args.resume
    record: dict[str, Any] = {"run_id": run_id, "dataset_id": dataset_id, "source_file": str(args.file) if args.file else None,
                             "created_utc": datetime.now(timezone.utc).isoformat(), "status": "running", "stages": []}
    completed = 0
    may_skip = bool(args.resume)
    active: dict[str, Any] | None = None
    write_run(record_path, record)
    try:
        for stage, label, script in STAGES:
            if may_skip and dataset_id and stage_complete(root, dataset_id, stage, args):
                completed += 1
                record["stages"].append({"stage": stage, "status": "already_complete", "elapsed_seconds": 0})
                progress.show(completed, f"Previously completed: {label}", newline=True)
                write_run(record_path, record)
                continue
            if stage == "loading" and args.resume:
                raise ValueError("The selected dataset has no completed Layer 0 import to resume.")
            may_skip = False
            log = logs / f"{completed + 1:02d}_{stage}.log"
            stage_started = time.perf_counter()
            active = {"stage": stage, "status": "running", "log": str(log)}
            record["stages"].append(active)
            write_run(record_path, record)
            command = command_for(project, script, dataset_id, args, loader_options)
            code = run_child(command, project, log, progress, completed, stage, label)
            active["elapsed_seconds"] = round(time.perf_counter() - stage_started, 3)
            active["exit_code"] = code
            if code:
                detail = failure_detail(log)
                if stage == "quality_control" and dataset_id:
                    qc = read_report(root / "layer1" / "profiling" / dataset_id / "quality_control.json") or {}
                    if qc.get("error"):
                        detail = str(qc["error"])[:350]
                raise RuntimeError(f"{label} stopped (exit {code}): {detail}")
            if stage == "loading":
                dataset_id = dataset_from_loader(log)
                record["dataset_id"] = dataset_id
            if not dataset_id or not stage_complete(root, dataset_id, stage, args):
                raise RuntimeError(f"{label} finished without all required output reports. Inspect {log}.")
            active["status"] = "complete"
            completed += 1
            progress.show(completed, f"Completed: {label}", newline=True)
            write_run(record_path, record)
            active = None
        record["status"] = "complete"
        summary = read_report(root / "layer1" / "profiling" / dataset_id / "summary.json") or {}
        narrative_status = summary.get("narrative", {}).get("status")
        if narrative_status == "local_fallback":
            print("Note: Groq report overview was unavailable; the local overview was saved.")
        print(f"Reports: {root / 'layer1' / 'profiling' / dataset_id}")
    except KeyboardInterrupt:
        record["status"] = "cancelled"
        if active:
            active["status"] = "cancelled"
        progress.show(completed, "Pipeline cancelled", newline=True)
    except Exception as exc:
        record.update(status="failed", error=str(exc))
        if active:
            active["status"] = "failed"
        progress.show(completed, "Pipeline stopped", newline=True)
        print(f"{exc}", file=sys.stderr)
        if dataset_id:
            print(f"Resume after resolving the issue: python run.py --resume {dataset_id}")
    finally:
        elapsed = time.perf_counter() - started
        if active and "elapsed_seconds" not in active:
            active["elapsed_seconds"] = round(time.perf_counter() - stage_started, 3)
        record["elapsed_seconds"] = round(elapsed, 3)
        record["completed_stages"] = completed
        record["total_stages"] = len(STAGES)
        write_run(record_path, record)
        print(f"Total time: {elapsed_text(elapsed)} ({elapsed:.1f} seconds)")
        print(f"Run log: {record_path}")
    return 0 if record["status"] == "complete" else (130 if record["status"] == "cancelled" else 1)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
        epilog="Other Layer 0 file-format arguments, such as --delimiter, --sheet and --record-tag, are forwarded to the loader.")
    parser.add_argument("file", nargs="?", type=Path, help="Input dataset (prompted if omitted)")
    parser.add_argument("--resume", help="Resume existing dataset ID from the first incomplete stage")
    parser.add_argument("--batch-size", type=int, help="Layer 0 and Layer 1 batch size")
    parser.add_argument("--window-hours", type=float, help="QC rolling window; defaults to a terminal prompt")
    parser.add_argument("--limits-file", type=Path, help="Optional measurement-specific QC limits JSON")
    parser.add_argument("--time-series-index", type=int)
    parser.add_argument("--min-baseline", type=int)
    parser.add_argument("--stuck-hours", type=float)
    parser.add_argument("--stuck-tolerance", type=float)
    parser.add_argument("--drift-threshold", type=float)
    parser.add_argument("--persistent-count", type=int)
    parser.add_argument("--skip-llm-interpretation", action="store_true", help="Skip the optional time-series LLM narrative")
    parser.add_argument("--skip-summary-llm", action="store_true", help="Generate the final overview locally without an LLM request")
    args, loader_options = parser.parse_known_args()
    if args.resume and (args.file or loader_options):
        parser.error("--resume cannot be combined with a new input file or Layer 0 format options.")
    if not args.resume:
        if args.file is None:
            try:
                entered = input("Dataset file path: ").strip().strip('\"\'')
            except (EOFError, KeyboardInterrupt):
                parser.error("Dataset path is required.")
            if not entered:
                parser.error("Dataset path is required.")
            args.file = Path(entered)
        args.file = args.file.expanduser().resolve()
        if not args.file.is_file():
            parser.error(f"Dataset file does not exist: {args.file}")
    if args.limits_file is not None:
        args.limits_file = args.limits_file.expanduser().resolve()
        if not args.limits_file.is_file():
            parser.error(f"QC limits file does not exist: {args.limits_file}")
    return run_pipeline(args, loader_options, Path(__file__).resolve().parent)


if __name__ == "__main__":
    raise SystemExit(main())
