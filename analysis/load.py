"""Load benchmark request and replica metric records from run folders."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

REQUEST_NUMERIC = (
    "rate",
    "repeat",
    "t_send",
    "ttft_s",
    "tpot_s",
    "e2e_s",
    "prompt_tokens",
    "output_tokens",
    "cached_tokens",
    "replica",
)
REQUEST_COLUMNS = (
    "session_id",
    "domain",
    "phase",
    "status",
    "policy",
    "mix",
    "rate",
    "repeat",
    "run",
    "duration",
    "t_send",
    "ttft_s",
    "tpot_s",
    "e2e_s",
    "prompt_tokens",
    "output_tokens",
    "cached_tokens",
    "replica",
)
METRIC_COLUMNS = (
    "run",
    "policy",
    "mix",
    "rate",
    "repeat",
    "t",
    "replica",
    "running",
    "waiting",
    "kv_cache_usage",
)


def _run_directories(root: Path) -> list[Path]:
    if not root.is_dir():
        raise FileNotFoundError(f"Run root does not exist or is not a directory: {root}")
    return sorted(path for path in root.iterdir() if path.is_dir())


def _metadata(run_dir: Path, config: dict) -> dict:
    labels = config["labels"]
    duration = config.get("duration_s")
    if duration is None:
        duration = config.get("duration")
    if duration is None:
        duration = 240
    return {
        "run": run_dir.name,
        "policy": labels["policy"],
        "mix": labels["mix"],
        "rate": float(labels["rate"]),
        "repeat": int(labels["repeat"]),
        "duration": float(duration),
    }


def _jsonl(path: Path):
    with path.open() as stream:
        for line_number, line in enumerate(stream, start=1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON in {path} line {line_number}") from exc


def _numeric_columns(frame: pd.DataFrame, columns: tuple[str, ...]) -> pd.DataFrame:
    for column in columns:
        if column in frame:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def load_runs(root: str | Path, kind: str = "grid") -> pd.DataFrame:
    """Load measure-phase requests, warning about run folders missing required files."""
    root = Path(root)
    run_dirs = _run_directories(root)
    skipped = [
        path.name
        for path in run_dirs
        if not (path / "summary.json").is_file()
        or not (path / "requests.jsonl").is_file()
    ]
    if skipped:
        print(
            "WARNING: skipped run folders missing summary.json or requests.jsonl: "
            + ", ".join(skipped),
            file=sys.stderr,
        )

    records = []
    for run_dir in run_dirs:
        if run_dir.name in skipped:
            continue
        config = json.loads((run_dir / "config.json").read_text())
        labels = config["labels"]
        if labels.get("kind", "grid") != kind:
            continue
        metadata = _metadata(run_dir, config)
        for request in _jsonl(run_dir / "requests.jsonl"):
            if request.get("phase") != "measure":
                continue
            records.append({**request, **metadata})

    frame = pd.DataFrame(records)
    frame = frame.where(pd.notna(frame), float("nan"))
    for column in REQUEST_COLUMNS:
        if column not in frame:
            frame[column] = pd.Series(dtype="object")
    return _numeric_columns(frame, REQUEST_NUMERIC)


def load_metrics(root: str | Path) -> pd.DataFrame:
    """Load replica metric snapshots within each run's measurement window."""
    records = []
    for run_dir in _run_directories(Path(root)):
        metrics_path = run_dir / "metrics.jsonl"
        config_path = run_dir / "config.json"
        if not metrics_path.is_file() or not config_path.is_file():
            continue

        config = json.loads(config_path.read_text())
        metadata = _metadata(run_dir, config)
        warmup = float(config.get("warmup", 0))
        measure_end = warmup + metadata["duration"]
        for metric in _jsonl(metrics_path):
            values = metric.get("values")
            if values is None:
                continue
            t = float(metric["t"])
            if not warmup <= t < measure_end:
                continue
            records.append(
                {
                    **{key: metadata[key] for key in ("run", "policy", "mix", "rate", "repeat")},
                    "t": t,
                    "replica": metric.get("replica"),
                    "running": values.get("running"),
                    "waiting": values.get("waiting"),
                    "kv_cache_usage": values.get("kv_cache_usage"),
                }
            )

    frame = pd.DataFrame(records, columns=METRIC_COLUMNS)
    return _numeric_columns(frame, ("rate", "repeat", "t", "replica", "running", "waiting",
                                    "kv_cache_usage"))
