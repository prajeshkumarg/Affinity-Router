"""Summarize a run folder: achieved load, latency percentiles, cache hit rate, goodput.

Goodput = measurement-window requests that finished OK and met BOTH SLOs, per second of the
measurement window. Requests with one output token have no TPOT and count as meeting it.

The SLO can be given later, so any run folder can be re-summarized once calibration fixes it:
    python -m bench.summary runs/<run> --slo-ttft 0.5 --slo-tpot 0.05
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    v = sorted(values)
    k = (len(v) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(v) - 1)
    return round(v[lo] + (v[hi] - v[lo]) * (k - lo), 4)


def latency_block(reqs: list[dict]) -> dict:
    ok = [r for r in reqs if r["status"] == "ok"]
    ttft = [r["ttft_s"] for r in ok if r["ttft_s"] is not None]
    tpot = [r["tpot_s"] for r in ok if r["tpot_s"] is not None]
    e2e = [r["e2e_s"] for r in ok]
    prompt = sum(r["prompt_tokens"] or 0 for r in ok)
    cached = [r["cached_tokens"] for r in ok if r["cached_tokens"] is not None]
    return {
        "requests": len(reqs),
        "ok": len(ok),
        "errors": len(reqs) - len(ok),
        "ttft_p50": pct(ttft, 0.5),
        "ttft_p95": pct(ttft, 0.95),
        "ttft_p99": pct(ttft, 0.99),
        "tpot_p50": pct(tpot, 0.5),
        "tpot_p95": pct(tpot, 0.95),
        "e2e_p50": pct(e2e, 0.5),
        "e2e_p95": pct(e2e, 0.95),
        "prompt_tokens": prompt,
        "cached_prompt_tokens": sum(cached) if cached else None,
        "cache_hit_rate": round(sum(cached) / prompt, 4) if cached and prompt else None,
    }


def meets_slo(r: dict, slo_ttft: float, slo_tpot: float) -> bool:
    if r["status"] != "ok" or r["ttft_s"] is None or r["ttft_s"] > slo_ttft:
        return False
    return r["tpot_s"] is None or r["tpot_s"] <= slo_tpot


def replica_cache_hit_rates(run_dir: Path, start: float, end: float) -> dict[str, float | None]:
    """Prefix-cache hit rate per replica from vLLM's own counters, over [start, end]."""
    path = run_dir / "metrics.jsonl"
    if not path.exists():
        return {}
    first: dict[str, dict] = {}
    last: dict[str, dict] = {}
    for line in path.open():
        row = json.loads(line)
        vals = row.get("values")
        if not vals or not (start <= row["t"] <= end):
            continue
        key = str(row["replica"])
        first.setdefault(key, vals)
        last[key] = vals
    out = {}
    for key in sorted(first):
        q = (last[key]["prefix_cache_queries"] or 0) - (first[key]["prefix_cache_queries"] or 0)
        h = (last[key]["prefix_cache_hits"] or 0) - (first[key]["prefix_cache_hits"] or 0)
        out[key] = round(h / q, 4) if q > 0 else None
    return out


def summarize(run_dir: Path, slo_ttft: float | None = None, slo_tpot: float | None = None) -> dict:
    cfg = json.loads((run_dir / "config.json").read_text())
    reqs = [json.loads(line) for line in (run_dir / "requests.jsonl").open()]
    window = cfg["duration_s"]
    measured = [r for r in reqs if r["phase"] == "measure"]
    out = {
        "run": run_dir.name,
        "labels": cfg.get("labels", {}),
        "offered_session_rate": cfg["rate"],
        "sessions_started_in_window": len({r["session_id"] for r in measured if r["turn"] == 0}),
        "achieved_request_rate": round(len(measured) / window, 4),
        "completed_request_rate": round(sum(r["status"] == "ok" for r in measured) / window, 4),
        "all": latency_block(measured),
        "by_domain": {
            d: latency_block([r for r in measured if r["domain"] == d])
            for d in sorted({r["domain"] for r in measured})
        },
        "replica_cache_hit_rate": replica_cache_hit_rates(
            run_dir, cfg["warmup"], cfg["warmup"] + window
        ),
        "by_replica": {
            str(rep): len([r for r in measured if r.get("replica") == rep])
            for rep in sorted({str(r.get("replica")) for r in measured})
        },
    }
    if slo_ttft is not None and slo_tpot is not None:
        good = [r for r in measured if meets_slo(r, slo_ttft, slo_tpot)]
        out["slo"] = {"ttft_s": slo_ttft, "tpot_s": slo_tpot}
        out["goodput_rps"] = round(len(good) / window, 4)
        out["slo_attainment"] = round(len(good) / len(measured), 4) if measured else None
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_dir", type=Path)
    p.add_argument("--slo-ttft", type=float)
    p.add_argument("--slo-tpot", type=float)
    p.add_argument("--write", action="store_true", help="overwrite summary.json")
    a = p.parse_args()
    s = summarize(a.run_dir, a.slo_ttft, a.slo_tpot)
    if a.write:
        (a.run_dir / "summary.json").write_text(json.dumps(s, indent=2))
    print(json.dumps(s, indent=2))


if __name__ == "__main__":
    main()
