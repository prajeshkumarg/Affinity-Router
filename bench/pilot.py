"""Router pilot (Phase 4 exit check): every policy x mix at a few rates, short runs, 2 replicas.

For each run it switches the router's policy, clears its session map, resets both replicas'
prefix caches, points the router's event log into the run folder, and runs bench.loadgen
through the router. SLO and theta come from configs/grid.yaml.

This is a short pilot, not the full grid (no repeats, shorter windows); the grid driver can
reuse the same steps.

Usage (router on :9000, replicas on :8000/:8001):
    python -m bench.pilot --rates 1.6 2.4
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from datetime import datetime
from pathlib import Path

import httpx
import yaml

from bench import loadgen


async def reset_router(router: str, policy: str, theta: int, events_log: Path) -> dict:
    async with httpx.AsyncClient(timeout=60) as c:
        r = await c.post(
            f"{router}/router/reset",
            json={
                "policy": policy,
                "theta": theta,
                "events_log": str(events_log),
                "reset_caches": True,
            },
        )
        r.raise_for_status()
        return r.json()


async def main_async(a) -> None:
    grid = yaml.safe_load(Path(a.grid).read_text())
    slo, theta = grid["slo"], grid["theta"]
    data = Path(os.environ["AR_DATA"])
    root = data / "pilot" / datetime.now().strftime("%Y%m%d-%H%M%S")
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    for rate in a.rates:
        for mix in a.mixes:
            for policy in a.policies:
                name = f"{policy}_{mix}_r{rate}"
                out = root / name
                out.mkdir(parents=True, exist_ok=True)
                state = await reset_router(a.router, policy, theta, out / "router_events.jsonl")
                print(f"== {name}  (router: {state})", flush=True)
                await loadgen.main_async(loadgen.parse_args([
                    "--trace", str(data / "traces" / f"mix_{mix}.jsonl"),
                    "--url", a.router, "--rate", str(rate), "--out", str(out),
                    "--warmup", str(a.warmup), "--duration", str(a.duration),
                    "--drain", str(a.drain), "--metrics-urls", a.backends,
                    "--slo-ttft", str(slo["ttft_s"]), "--slo-tpot", str(slo["tpot_s"]),
                    "--label", f"policy={policy}", "--label", f"mix={mix}",
                    "--label", f"rate={rate}", "--label", "kind=pilot",
                    "--label", f"theta={theta}",
                ]))  # fmt: skip
                s = json.loads((out / "summary.json").read_text())
                rows.append({
                    "policy": policy, "mix": mix, "rate": rate,
                    "goodput_rps": s.get("goodput_rps"),
                    "slo_attainment": s.get("slo_attainment"),
                    "ttft_p50": s["all"]["ttft_p50"], "ttft_p95": s["all"]["ttft_p95"],
                    "tpot_p50": s["all"]["tpot_p50"],
                    "cache_hit_rate": s["all"]["cache_hit_rate"],
                    "replica_cache_hit_rate": s.get("replica_cache_hit_rate"),
                    "by_replica": s.get("by_replica"),
                })  # fmt: skip
                (root / "pilot.json").write_text(json.dumps(rows, indent=2))

    lines = [
        "| rate | mix | policy | goodput req/s | SLO att. | TTFT p50 | TTFT p95 | cache hit |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        hit = r["cache_hit_rate"]
        if hit is None and r["replica_cache_hit_rate"]:
            vals = [v for v in r["replica_cache_hit_rate"].values() if v is not None]
            hit = round(sum(vals) / len(vals), 3) if vals else None
        lines.append(
            f"| {r['rate']} | {r['mix']} | {r['policy']} | {r['goodput_rps']} | "
            f"{r['slo_attainment']} | {r['ttft_p50']} | {r['ttft_p95']} | {hit} |"
        )
    (root / "pilot.md").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines) + f"\n\nSaved to {root}")


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--grid", default="configs/grid.yaml")
    p.add_argument("--router", default="http://127.0.0.1:9000")
    p.add_argument("--backends", default="http://127.0.0.1:8000,http://127.0.0.1:8001")
    p.add_argument("--rates", type=float, nargs="+", default=[1.6, 2.4])
    p.add_argument("--mixes", nargs="+", default=["50_50", "70_30", "90_10"])
    p.add_argument("--policies", nargs="+", default=["static", "least_loaded", "affinity"])
    p.add_argument("--warmup", type=float, default=20)
    p.add_argument("--duration", type=float, default=90)
    p.add_argument("--drain", type=float, default=30)
    asyncio.run(main_async(p.parse_args()))


if __name__ == "__main__":
    main()
