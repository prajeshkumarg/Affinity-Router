"""Calibrate one replica: unloaded latency -> SLO, rate sweep -> capacity -> grid rate levels.

Runs against a single vLLM server (no router), using the 50:50 trace so both domains are present:
  1. Baseline: very light load. Median TTFT and TPOT here define the SLO:
         SLO_TTFT = ttft_factor * baseline p50 TTFT,  SLO_TPOT = tpot_factor * baseline p50 TPOT
  2. Sweep: increasing session rates; stops after two points in a row below the attainment target.
     Capacity = highest rate whose SLO attainment >= --attainment (default 0.9).
  3. Grid: rate levels for the 2-replica grid = 2 * capacity * --grid-fractions.

The prefix cache is reset before every run, so runs do not inherit each other's cache.

Writes $AR_DATA/calibration/<timestamp>/{baseline/, rate_*/, calibration.json, grid.yaml}.

Usage (vLLM on port 8000):
    python -m bench.calibrate --url http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from datetime import datetime
from pathlib import Path

import yaml

from bench import loadgen
from bench.summary import summarize


async def one_run(
    args, out: Path, rate: float, warmup: float, duration: float, drain: float
) -> dict:
    lg_args = loadgen.parse_args(
        [
            "--trace", args.trace, "--url", args.url, "--rate", str(rate), "--out", str(out),
            "--warmup", str(warmup), "--duration", str(duration), "--drain", str(drain),
            "--metrics-urls", args.url, "--reset-urls", args.url, "--seed", str(args.seed),
            "--label", "kind=calibration", "--label", f"rate={rate}",
        ]
    )  # fmt: skip
    await loadgen.main_async(lg_args)
    return json.loads((out / "config.json").read_text())


async def main_async(args) -> None:
    root = Path(os.environ["AR_DATA"]) / "calibration" / datetime.now().strftime("%Y%m%d-%H%M%S")
    root.mkdir(parents=True, exist_ok=True)

    print("== baseline ==", flush=True)
    base_dir = root / "baseline"
    cfg = await one_run(args, base_dir, args.baseline_rate, 10, args.baseline_duration, 60)
    base = summarize(base_dir)["all"]
    if not base["ttft_p50"] or not base["tpot_p50"]:
        raise SystemExit(f"baseline produced no usable requests: {base}")
    slo_ttft = round(args.ttft_factor * base["ttft_p50"], 4)
    slo_tpot = round(args.tpot_factor * base["tpot_p50"], 5)
    print(
        f"baseline TTFT p50={base['ttft_p50']}s TPOT p50={base['tpot_p50']}s -> "
        f"SLO TTFT<={slo_ttft}s TPOT<={slo_tpot}s",
        flush=True,
    )

    sweep, below = [], 0
    for rate in args.rates:
        print(f"== rate {rate} sessions/s ==", flush=True)
        d = root / f"rate_{rate}"
        await one_run(args, d, rate, args.warmup, args.duration, args.drain)
        s = summarize(d, slo_ttft, slo_tpot)
        point = {
            "rate": rate,
            "achieved_request_rate": s["achieved_request_rate"],
            "goodput_rps": s["goodput_rps"],
            "slo_attainment": s["slo_attainment"],
            "ttft_p50": s["all"]["ttft_p50"],
            "ttft_p95": s["all"]["ttft_p95"],
            "tpot_p50": s["all"]["tpot_p50"],
            "tpot_p95": s["all"]["tpot_p95"],
            "cache_hit_rate": s["all"]["cache_hit_rate"],
            "errors": s["all"]["errors"],
        }
        sweep.append(point)
        print(json.dumps(point), flush=True)
        below = below + 1 if (point["slo_attainment"] or 0) < args.attainment else 0
        if below >= 2:
            break

    ok = [p["rate"] for p in sweep if (p["slo_attainment"] or 0) >= args.attainment]
    capacity = max(ok) if ok else None
    grid_rates = [round(2 * capacity * f, 3) for f in args.grid_fractions] if capacity else None
    result = {
        "trace": args.trace,
        "cache_reset_worked": all(cfg.get("cache_reset", {}).values()) or None,
        "baseline": base,
        "slo": {
            "ttft_s": slo_ttft,
            "tpot_s": slo_tpot,
            "ttft_factor": args.ttft_factor,
            "tpot_factor": args.tpot_factor,
        },
        "attainment_target": args.attainment,
        "sweep": sweep,
        "single_replica_capacity_sessions_per_s": capacity,
        "grid_rates_sessions_per_s": grid_rates,
    }
    (root / "calibration.json").write_text(json.dumps(result, indent=2))
    grid = {
        "slo": {"ttft_s": slo_ttft, "tpot_s": slo_tpot},
        "rates_sessions_per_s": grid_rates,
        "calibrated_from": str(root),
    }
    (root / "grid.yaml").write_text(yaml.safe_dump(grid, sort_keys=False))
    print(
        "\n"
        + json.dumps(
            {
                k: result[k]
                for k in (
                    "slo",
                    "single_replica_capacity_sessions_per_s",
                    "grid_rates_sessions_per_s",
                )
            },
            indent=2,
        )
    )
    print(f"\nSaved to {root}  (copy grid.yaml values into configs/grid.yaml)")


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    data = os.environ.get("AR_DATA", "artifacts")
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--trace", default=f"{data}/traces/mix_50_50.jsonl")
    p.add_argument("--baseline-rate", type=float, default=0.1)
    p.add_argument("--baseline-duration", type=float, default=150)
    p.add_argument("--rates", type=float, nargs="+", default=[0.5, 1, 1.5, 2, 3, 4, 6, 8])
    p.add_argument("--warmup", type=float, default=20)
    p.add_argument("--duration", type=float, default=90)
    p.add_argument("--drain", type=float, default=30)
    p.add_argument("--ttft-factor", type=float, default=5.0)
    p.add_argument("--tpot-factor", type=float, default=3.0)
    p.add_argument("--attainment", type=float, default=0.9)
    p.add_argument("--grid-fractions", type=float, nargs="+", default=[0.4, 0.6, 0.8, 1.0, 1.2])
    p.add_argument("--seed", type=int, default=0)
    asyncio.run(main_async(p.parse_args()))


if __name__ == "__main__":
    main()
