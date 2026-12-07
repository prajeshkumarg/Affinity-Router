import asyncio
import json

import pytest

from bench import grid
from bench.grid import (
    is_complete_run,
    iter_runs,
    reset_router,
    run_matches,
    run_name,
    validate_config,
)


def test_grid_dimensions_and_names():
    config = {
        "mixes": ["50_50"],
        "rates_sessions_per_s": [1.6],
        "policies": ["static", "affinity"],
        "repeats": 2,
    }

    runs = list(iter_runs(config))

    assert len(runs) == 4
    assert run_name(runs[0]) == "static_50_50_r1.6_rep0"
    assert run_name(runs[-1]) == "affinity_50_50_r1.6_rep1"


def test_grid_dimensions_can_be_selected():
    config = {
        "mixes": ["50_50", "90_10"],
        "rates_sessions_per_s": [1.0, 2.0],
        "policies": ["static", "affinity"],
        "repeats": 3,
    }

    runs = list(
        iter_runs(
            config,
            mixes=["90_10"],
            rates=[2.0],
            policies=["affinity"],
            repeats=[2],
        )
    )

    assert runs == [{"mix": "90_10", "rate": 2.0, "policy": "affinity", "repeat": 2}]
    assert run_name(runs[0]) == "affinity_90_10_r2_rep2"


def test_only_complete_valid_run_folders_are_skipped(tmp_path):
    assert not is_complete_run(tmp_path)

    for filename in ("config.json", "requests.jsonl", "metrics.jsonl"):
        (tmp_path / filename).write_text("{}\n")
    (tmp_path / "summary.json").write_text(json.dumps({"all": {"requests": 1}}))
    assert is_complete_run(tmp_path)

    (tmp_path / "summary.json").write_text("{")
    assert not is_complete_run(tmp_path)


def test_run_matches_detects_different_settings(tmp_path):
    run = {"policy": "affinity", "mix": "50_50", "rate": 3.0, "repeat": 0}
    config = {"theta": 4}
    stored = {
        "labels": {
            "policy": "affinity",
            "mix": "50_50",
            "rate": "3",
            "repeat": "0",
            "kind": "pilot",
            "theta": "4",
        },
        "warmup": 2,
        "duration": 10,
        "duration_s": 10,
        "drain": 5,
        "think_mean": 1.0,
        "seed": 0,
    }
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(stored))

    assert run_matches(tmp_path, run, config, 2, 10, 5, 1.0, 0, "pilot")

    stored["duration"] = 20
    config_path.write_text(json.dumps(stored))
    assert not run_matches(tmp_path, run, config, 2, 10, 5, 1.0, 0, "pilot")

    config_path.write_text("{")
    assert not run_matches(tmp_path, run, config, 2, 10, 5, 1.0, 0, "pilot")


def test_iter_runs_repeat_outer_order():
    config = {
        "mixes": ["50_50", "90_10"],
        "rates_sessions_per_s": [1.0],
        "policies": ["static"],
        "repeats": 2,
    }

    runs = list(iter_runs(config, order="repeat-outer"))

    assert [run["repeat"] for run in runs[:2]] == [0, 0]
    assert [run["repeat"] for run in runs[-2:]] == [1, 1]


def test_validate_config_reports_missing_keys():
    with pytest.raises(KeyError, match="rates_sessions_per_s"):
        validate_config({"mixes": []})


def test_reset_router_rejects_dirty_state(monkeypatch, tmp_path):
    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"policy": "static", "inflight": [1, 0]}

    class FakeClient:
        def __init__(self, timeout):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, traceback):
            return False

        async def post(self, url, json):
            return FakeResponse()

    monkeypatch.setattr(grid.httpx, "AsyncClient", FakeClient)
    with pytest.raises(RuntimeError, match="clean static state"):
        asyncio.run(reset_router("http://router", "static", 4, tmp_path / "events.jsonl"))
