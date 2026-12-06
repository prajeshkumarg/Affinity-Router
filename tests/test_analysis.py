import json

import numpy as np
import pandas as pd

from analysis.aggregate import across_repeats, crossover, per_run
from analysis.load import load_metrics, load_runs


def _write_run(
    root,
    name,
    requests,
    *,
    policy="static",
    mix="50_50",
    rate="1.0",
    repeat="0",
    duration=10,
    warmup=2,
    kind="grid",
    metrics=None,
    summary=True,
):
    run_dir = root / name
    run_dir.mkdir(parents=True)
    (run_dir / "config.json").write_text(
        json.dumps(
            {
                "labels": {
                    "policy": policy,
                    "mix": mix,
                    "rate": rate,
                    "repeat": repeat,
                    "kind": kind,
                    "theta": "4",
                },
                "duration_s": duration,
                "warmup": warmup,
            }
        )
    )
    (run_dir / "requests.jsonl").write_text(
        "".join(json.dumps(request) + "\n" for request in requests)
    )
    (run_dir / "metrics.jsonl").write_text(
        "".join(json.dumps(metric) + "\n" for metric in (metrics or []))
    )
    if summary:
        (run_dir / "summary.json").write_text("{}")
    return run_dir


def _request(
    phase="measure",
    status="ok",
    ttft=0.2,
    tpot=None,
    prompt=20,
    output=5,
    cached=5,
    replica=0,
    domain="finance",
):
    return {
        "session_id": "s1",
        "domain": domain,
        "phase": phase,
        "t_send": 1.0,
        "ttft_s": ttft,
        "tpot_s": tpot,
        "e2e_s": 1.0,
        "prompt_tokens": prompt,
        "output_tokens": output,
        "cached_tokens": cached,
        "replica": replica,
        "status": status,
    }


def test_goodput_and_attainment_include_nan_tpot_but_reject_timeout():
    frame = pd.DataFrame(
        [
            {"run": "r", "policy": "static", "mix": "50_50", "rate": 1, "repeat": 0,
             "duration": 10, **_request(tpot=None)},
            {"run": "r", "policy": "static", "mix": "50_50", "rate": 1, "repeat": 0,
             "duration": 10, **_request(status="timeout", ttft=np.nan, tpot=np.nan)},
            {"run": "r", "policy": "static", "mix": "50_50", "rate": 1, "repeat": 0,
             "duration": 10, **_request(ttft=0.5, tpot=0.02)},
        ]
    )

    result = per_run(frame, 0.3, 0.0471).iloc[0]

    assert result["n_requests"] == 3
    assert result["n_ok"] == 2
    assert result["slo_attainment"] == 1 / 3
    assert result["goodput_rps"] == 0.1
    assert result["error_rate"] == 1 / 3


def test_warmup_and_drain_rows_are_excluded(tmp_path):
    _write_run(
        tmp_path,
        "static_50_50_r1_rep0",
        [_request(phase="warmup"), _request(), _request(phase="drain", status="timeout")],
    )

    requests = load_runs(tmp_path)
    result = per_run(requests, 0.3, 0.0471).iloc[0]

    assert len(requests) == 1
    assert result["n_requests"] == 1
    assert result["slo_attainment"] == 1.0


def test_metrics_are_limited_to_measurement_window_and_non_null_values(tmp_path):
    _write_run(
        tmp_path,
        "static_50_50_r1_rep0",
        [_request()],
        metrics=[
            {"t": 1, "replica": 0, "values": {"running": 99}},
            {"t": 3, "replica": 0, "values": {"running": 2, "waiting": 1}},
            {"t": 4, "replica": 1, "values": None},
            {"t": 12, "replica": 0, "values": {"running": 88}},
        ],
    )

    metrics = load_metrics(tmp_path)

    assert list(metrics["t"]) == [3]
    assert list(metrics["running"]) == [2]


def test_repeat_confidence_intervals_for_one_and_three_repeats():
    rows = [
        {"run": "one", "policy": "static", "mix": "50_50", "rate": 1, "repeat": 0,
         "slo_attainment": 0.5, "goodput_rps": 1.0},
    ]
    single = across_repeats(pd.DataFrame(rows)).iloc[0]
    assert single["slo_attainment_ci"] == 0
    assert single["goodput_rps_ci"] == 0

    rows = [
        {
            "run": str(index),
            "policy": "static",
            "mix": "50_50",
            "rate": 1,
            "repeat": index,
            "slo_attainment": value,
            "goodput_rps": value,
        }
        for index, value in enumerate((0.2, 0.5, 0.8))
    ]
    three = across_repeats(pd.DataFrame(rows)).iloc[0]
    assert three["n_repeats"] == 3
    assert three["slo_attainment_mean"] == 0.5
    assert np.isclose(three["slo_attainment_ci"], 1.96 * 0.3 / np.sqrt(3))


def test_crossover_delta_sign_significance_and_threshold():
    rows = []
    for policy, attainment, ci, goodput in (
        ("static", 0.5, 0.02, 1.0),
        ("affinity", 0.7, 0.02, 1.5),
    ):
        rows.append(
            {
                "policy": policy,
                "mix": "50_50",
                "rate": 1.0,
                "slo_attainment_mean": attainment,
                "slo_attainment_ci": ci,
                "goodput_rps_mean": goodput,
                "goodput_rps_ci": 0.1,
            }
        )
    rows.extend(
        [
            {
                "policy": "static",
                "mix": "70_30",
                "rate": 1.0,
                "slo_attainment_mean": 0.6,
                "slo_attainment_ci": 0.02,
                "goodput_rps_mean": 1.0,
                "goodput_rps_ci": 0.1,
            },
            {
                "policy": "affinity",
                "mix": "70_30",
                "rate": 1.0,
                "slo_attainment_mean": 0.5,
                "slo_attainment_ci": 0.02,
                "goodput_rps_mean": 0.8,
                "goodput_rps_ci": 0.1,
            },
        ]
    )

    deltas, thresholds = crossover(pd.DataFrame(rows))

    winning = deltas.loc[deltas["mix"].eq("50_50")].iloc[0]
    assert np.isclose(winning["delta_attainment"], 0.2)
    assert winning["delta_goodput"] == 0.5
    assert winning["significant"]
    assert thresholds.loc[thresholds["mix"].eq("50_50"),
                          "lowest_rate_affinity_beats_static"].iloc[0] == 1.0
    assert thresholds.loc[thresholds["mix"].eq("70_30"),
                          "lowest_rate_affinity_beats_static"].iloc[0] is None


def test_incomplete_run_folders_are_skipped_with_warning(tmp_path, capsys):
    _write_run(tmp_path, "complete", [_request()])
    incomplete = tmp_path / "incomplete"
    incomplete.mkdir()
    (incomplete / "requests.jsonl").write_text("{}\n")

    frame = load_runs(tmp_path)

    assert set(frame["run"]) == {"complete"}
    assert "incomplete" in capsys.readouterr().err


def test_cache_hit_rate_ignores_rows_with_null_cached_tokens():
    frame = pd.DataFrame(
        [
            {"run": "r", "policy": "static", "mix": "50_50", "rate": 1, "repeat": 0,
             "duration": 10, **_request(prompt=100, cached=None)},
            {"run": "r", "policy": "static", "mix": "50_50", "rate": 1, "repeat": 0,
             "duration": 10, **_request(prompt=20, cached=5)},
        ]
    )

    result = per_run(frame, 0.3, 0.0471).iloc[0]

    assert result["cache_hit_rate"] == 0.25
