"""Run or resume the fixed policy x mix x rate x repeat benchmark grid.

Usage (router on :9000, replicas on :8000/:8001):
    python -m bench.grid
    python -m bench.grid --order repeat-outer --session-stride 500
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import sys
from pathlib import Path

import httpx
import yaml

from bench import loadgen

RUN_FILES = ("config.json", "requests.jsonl", "metrics.jsonl", "summary.json")


def rate_label(rate: float) -> str:
    return f"{rate:g}"


def iter_runs(
    config: dict,
    mixes: list[str] | None = None,
    rates: list[float] | None = None,
    policies: list[str] | None = None,
    repeats: list[int] | None = None,
    *,
    order: str = "mix-outer",
):
    """Yield the configured run dimensions in a stable, reproducible order."""
    selected_mixes = mixes or config["mixes"]
    selected_rates = rates or config["rates_sessions_per_s"]
    selected_policies = policies or config["policies"]
    selected_repeats = repeats or range(config["repeats"])

    if order == "repeat-outer":
        dimensions = (
            (repeat, mix, rate, policy)
            for repeat in selected_repeats
            for mix in selected_mixes
            for rate in selected_rates
            for policy in selected_policies
        )
    elif order == "mix-outer":
        dimensions = (
            (repeat, mix, rate, policy)
            for mix in selected_mixes
            for rate in selected_rates
            for policy in selected_policies
            for repeat in selected_repeats
        )
    else:
        raise ValueError("order must be 'repeat-outer' or 'mix-outer'")

    for repeat, mix, rate, policy in dimensions:
        yield {
            "mix": mix,
            "rate": float(rate),
            "policy": policy,
            "repeat": int(repeat),
        }


def run_name(run: dict) -> str:
    return (
        f"{run['policy']}_{run['mix']}_r{rate_label(run['rate'])}"
        f"_rep{run['repeat']}"
    )


def is_complete_run(path: Path) -> bool:
    if not all((path / filename).is_file() for filename in RUN_FILES):
        return False
    try:
        summary = json.loads((path / "summary.json").read_text())
        run_config = json.loads((path / "config.json").read_text())
    except (OSError, json.JSONDecodeError):
        return False
    return (
        isinstance(run_config, dict)
        and isinstance(summary, dict)
        and isinstance(summary.get("all"), dict)
    )


def run_matches(
    path: Path,
    run: dict,
    config: dict,
    warmup: float,
    duration: float,
    drain: float,
    think_mean: float,
    seed: int,
    kind: str,
) -> bool:
    try:
        run_config = json.loads((path / "config.json").read_text())
        labels = run_config["labels"]
        return (
            labels["policy"] == run["policy"]
            and labels["mix"] == run["mix"]
            and float(labels["rate"]) == run["rate"]
            and int(labels["repeat"]) == run["repeat"]
            and labels["kind"] == kind
            and int(labels["theta"]) == int(config["theta"])
            and float(run_config["warmup"]) == warmup
            and float(run_config["duration"]) == duration
            and float(run_config["duration_s"]) == duration
            and float(run_config["drain"]) == drain
            and float(run_config["think_mean"]) == think_mean
            and int(run_config["seed"]) == seed
        )
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
        return False


def validate_config(config: dict) -> None:
    required = (
        "mixes",
        "rates_sessions_per_s",
        "policies",
        "repeats",
        "theta",
        "warmup_s",
        "duration_s",
        "drain_s",
        "think_mean_s",
        "slo",
    )
    missing = [key for key in required if key not in config]
    slo = config.get("slo")
    if not isinstance(slo, dict):
        missing.extend(("slo.ttft_s", "slo.tpot_s"))
    else:
        missing.extend(f"slo.{key}" for key in ("ttft_s", "tpot_s") if key not in slo)
    if missing:
        raise KeyError(f"Grid config is missing required keys: {', '.join(missing)}")


async def reset_router(
    router: str, policy: str, theta: int, events_log: Path
) -> dict:
    async with httpx.AsyncClient(timeout=60) as client:
        response = await client.post(
            f"{router}/router/reset",
            json={
                "policy": policy,
                "theta": theta,
                "events_log": str(events_log),
            },
        )
        response.raise_for_status()
        state = response.json()
    if state.get("policy") != policy or any(state.get("inflight", [])):
        raise RuntimeError(f"Router did not reset to a clean {policy} state: {state}")
    return state


async def main_async(args) -> None:
    config = yaml.safe_load(Path(args.grid).read_text())
    validate_config(config)
    data = Path(os.environ["AR_DATA"])
    default_root = "pilot-grid" if args.kind == "pilot" else "runs"
    root = Path(args.run_root) if args.run_root else data / default_root

    warmup = config["warmup_s"] if args.warmup is None else args.warmup
    duration = config["duration_s"] if args.duration is None else args.duration
    drain = config["drain_s"] if args.drain is None else args.drain
    think_mean = config["think_mean_s"] if args.think_mean is None else args.think_mean
    slo = config["slo"]
    backends = [url for url in args.backends.split(",") if url]
    if not backends:
        raise ValueError("At least one backend URL is required")

    repeats = (
        args.repeat_indices
        if args.repeat_indices is not None
        else range(args.repeats if args.repeats is not None else config["repeats"])
    )
    runs = list(
        iter_runs(
            config,
            mixes=args.mixes,
            rates=args.rates,
            policies=args.policies,
            repeats=repeats,
            order=args.order,
        )
    )
    if not runs:
        raise ValueError("The selected grid contains no runs")

    if args.session_stride > 0:
        expected_sessions = math.ceil(max(run["rate"] for run in runs) * (warmup + duration)) + 50
        max_repeat = max(run["repeat"] for run in runs)
        for mix in sorted({run["mix"] for run in runs}):
            trace = data / "traces" / f"mix_{mix}.jsonl"
            with trace.open() as trace_file:
                session_count = sum(1 for _ in trace_file)
            required_sessions = args.session_stride * max_repeat + expected_sessions
            if required_sessions > session_count:
                raise ValueError(
                    f"Trace {trace} has {session_count} sessions, but the selected grid "
                    f"requires {required_sessions} with --session-stride {args.session_stride}"
                )

    root.mkdir(parents=True, exist_ok=True)
    completed = 0
    skipped = 0
    failed = []
    for run in runs:
        name = run_name(run)
        out = root / name
        seed = args.seed_base + run["repeat"]
        complete = is_complete_run(out)
        if complete and run_matches(
            out, run, config, warmup, duration, drain, think_mean, seed, args.kind
        ):
            skipped += 1
            print(f"SKIP {name}: complete matching result files already exist", flush=True)
            continue
        if complete:
            print(f"RERUN {name}: existing result has different settings", flush=True)
        try:
            out.mkdir(parents=True, exist_ok=True)
            events_log = out / "router_events.jsonl"
            events_log.unlink(missing_ok=True)
            router_state = await reset_router(
                args.router, run["policy"], config["theta"], events_log
            )
            print(
                f"== {name} seed={seed} router={router_state}",
                flush=True,
            )
            loadgen_args = [
                "--trace",
                str(data / "traces" / f"mix_{run['mix']}.jsonl"),
                "--url",
                args.router,
                "--rate",
                str(run["rate"]),
                "--out",
                str(out),
                "--warmup",
                str(warmup),
                "--duration",
                str(duration),
                "--drain",
                str(drain),
                "--think-mean",
                str(think_mean),
                "--seed",
                str(seed),
                "--session-offset",
                str(args.session_stride * run["repeat"]),
                "--metrics-urls",
                args.backends,
                "--reset-urls",
                args.backends,
                "--slo-ttft",
                str(slo["ttft_s"]),
                "--slo-tpot",
                str(slo["tpot_s"]),
                "--label",
                f"policy={run['policy']}",
                "--label",
                f"mix={run['mix']}",
                "--label",
                f"rate={rate_label(run['rate'])}",
                "--label",
                f"repeat={run['repeat']}",
                "--label",
                f"kind={args.kind}",
                "--label",
                f"theta={config['theta']}",
            ]
            await loadgen.main_async(loadgen.parse_args(loadgen_args))
            if not is_complete_run(out):
                raise RuntimeError(f"Run {name} finished without complete result files")
            completed += 1
        except Exception as exc:
            print(f"FAIL {name}: {exc!r}", flush=True)
            failed.append(name)

    print(
        f"Grid complete: {completed} run(s) executed, {skipped} skipped, "
        f"{len(failed)} failed; output={root}",
        flush=True,
    )
    if failed:
        print(f"Failed runs: {', '.join(failed)}", flush=True)
        sys.exit(1)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--grid", default="configs/grid.yaml")
    parser.add_argument("--router", default="http://127.0.0.1:9000")
    parser.add_argument("--backends", default="http://127.0.0.1:8000,http://127.0.0.1:8001")
    parser.add_argument("--run-root", default=None, help="result root (default: $AR_DATA/runs)")
    parser.add_argument("--mixes", nargs="+")
    parser.add_argument("--rates", type=float, nargs="+")
    parser.add_argument("--policies", nargs="+")
    parser.add_argument("--repeat-indices", type=int, nargs="+")
    parser.add_argument("--repeats", type=int, help="run repeat indices 0 through N-1")
    parser.add_argument("--seed-base", type=int, default=0)
    parser.add_argument("--warmup", type=float)
    parser.add_argument("--duration", type=float)
    parser.add_argument("--drain", type=float)
    parser.add_argument("--think-mean", type=float)
    parser.add_argument(
        "--session-stride",
        type=int,
        default=0,
        help="session offset per repeat index",
    )
    parser.add_argument(
        "--order",
        choices=("repeat-outer", "mix-outer"),
        default="repeat-outer",
    )
    parser.add_argument("--kind", choices=("grid", "pilot"), default="grid")
    return parser.parse_args(argv)


def main(argv=None) -> None:
    asyncio.run(main_async(parse_args(argv)))


if __name__ == "__main__":
    main()
