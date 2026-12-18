"""Export the measured grid results to one JSON file for the dashboard's Results tab.

Everything here is computed from the recorded runs; nothing is modelled or extrapolated.

Usage (from the repository root):
    python -m dashboard.export_results --runs "$AR_DATA/runs" --out dashboard/static/results.json
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import yaml

ROOT = Path(__file__).resolve().parents[1]
POLICIES = ("static", "least_loaded", "affinity")

# Two-sided 95% t quantiles, df = n - 1 (repeats per cell are small).
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


def ci95(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    return T975.get(len(values) - 1, 1.96) * stdev(values) / math.sqrt(len(values))


def paired_p(a: list[float], b: list[float]) -> float | None:
    """Two-sided paired t-test p-value (scipy if available)."""
    if len(a) != len(b) or len(a) < 2:
        return None
    try:
        from scipy import stats
    except ImportError:
        return None
    if all(abs(x - y) < 1e-12 for x, y in zip(a, b)):
        return 1.0
    return float(stats.ttest_rel(a, b).pvalue)


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def load_runs(runs: Path, slo_ttft: float, slo_tpot: float) -> list[dict]:
    out = []
    for run in sorted(p for p in runs.iterdir() if (p / "summary.json").is_file()):
        config = json.loads((run / "config.json").read_text())
        labels = config["labels"]
        if labels.get("kind", "grid") != "grid":
            continue
        good = total = failed = 0
        by_domain = defaultdict(lambda: [0, 0])
        prompt = cached = 0
        for r in read_jsonl(run / "requests.jsonl"):
            if r.get("phase") != "measure":
                continue
            ok = r.get("status") == "ok"
            meet = (ok and r.get("ttft_s") is not None and r["ttft_s"] <= slo_ttft
                    and (r.get("tpot_s") is None or r["tpot_s"] <= slo_tpot))
            total += 1
            good += meet
            failed += not ok
            by_domain[r["domain"]][0] += meet
            by_domain[r["domain"]][1] += 1
            if ok:
                prompt += r.get("prompt_tokens") or 0
                cached += r.get("cached_tokens") or 0
        lo, hi = config["warmup"], config["warmup"] + config["duration"]
        load = defaultdict(list)
        for m in read_jsonl(run / "metrics.jsonl"):
            if lo <= m["t"] <= hi:
                v = m["values"]
                load[int(m["replica"])].append((v.get("running") or 0) + (v.get("waiting") or 0))
        summary = json.loads((run / "summary.json").read_text())
        out.append({
            "policy": labels["policy"], "mix": labels["mix"], "rate": float(labels["rate"]),
            "repeat": int(labels["repeat"]),
            "attainment": good / total if total else None,
            "goodput": summary.get("goodput_rps"),
            "requests": total, "failed_requests": failed,
            "domain_attainment": {d: g / n for d, (g, n) in by_domain.items() if n},
            "cache_hit": cached / prompt if prompt else None,
            "gpu_requests": [mean(load[i]) if load[i] else None for i in (0, 1)],
        })
    return out


def aggregate(runs: list[dict]) -> dict:
    cells = defaultdict(list)
    for r in runs:
        cells[(r["mix"], r["policy"], r["rate"])].append(r)
    mixes = sorted({r["mix"] for r in runs})
    rates = sorted({r["rate"] for r in runs})
    agg = []
    for (mix, policy, rate), rs in sorted(cells.items()):
        rs.sort(key=lambda r: r["repeat"])
        att = [r["attainment"] for r in rs]
        agg.append({
            "mix": mix, "policy": policy, "rate": rate, "n": len(rs),
            "attainment": mean(att), "attainment_ci95": ci95(att), "attainment_runs": att,
            "goodput": mean(r["goodput"] for r in rs),
            "goodput_ci95": ci95([r["goodput"] for r in rs]),
            "finance_attainment": mean(r["domain_attainment"].get("finance", math.nan) for r in rs),
            "coding_attainment": mean(r["domain_attainment"].get("coding", math.nan) for r in rs),
            "cache_hit": mean(r["cache_hit"] for r in rs if r["cache_hit"] is not None),
            "gpu0_requests": mean(r["gpu_requests"][0] for r in rs),
            "gpu1_requests": mean(r["gpu_requests"][1] for r in rs),
            "failed_requests": sum(r["failed_requests"] for r in rs),
        })
    index = {(c["mix"], c["policy"], c["rate"]): c for c in agg}
    diff = []
    for mix in mixes:
        for rate in rates:
            a, s = index.get((mix, "affinity", rate)), index.get((mix, "static", rate))
            if not a or not s:
                continue
            d = [x - y for x, y in zip(a["attainment_runs"], s["attainment_runs"])]
            p = paired_p(a["attainment_runs"], s["attainment_runs"])
            diff.append({"mix": mix, "rate": rate, "diff": mean(d), "ci95": ci95(d), "p": p,
                         "significant": p is not None and p < 0.05})
    capacity = []
    for mix in mixes:
        for policy in POLICIES:
            for target in (0.90, 0.95):
                ok = [c["rate"] for c in agg if c["mix"] == mix and c["policy"] == policy
                      and c["attainment"] >= target]
                tested = max(c["rate"] for c in agg if c["mix"] == mix)
                capacity.append({"mix": mix, "policy": policy, "target": target,
                                 "max_load": max(ok) if ok else None,
                                 "at_max_tested": bool(ok) and max(ok) == tested})
    return {"mixes": mixes, "rates": rates, "cells": agg, "affinity_minus_static": diff,
            "capacity": capacity}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, default=ROOT / "artifacts" / "runs")
    parser.add_argument("--grid", type=Path, default=ROOT / "configs" / "grid.yaml")
    parser.add_argument("--out", type=Path,
                        default=Path(__file__).resolve().parent / "static" / "results.json")
    parser.add_argument("--hardware", default="2x NVIDIA A100 40GB (NYU HPC Cloud Bursting)")
    args = parser.parse_args()
    grid = yaml.safe_load(args.grid.read_text())
    slo_ttft, slo_tpot = float(grid["slo"]["ttft_s"]), float(grid["slo"]["tpot_s"])
    runs = load_runs(args.runs, slo_ttft, slo_tpot)
    if not runs:
        raise SystemExit(f"no grid runs found under {args.runs}")
    result = aggregate(runs)
    result["meta"] = {
        "runs": len(runs), "requests": sum(r["requests"] for r in runs),
        "failed_requests": sum(r["failed_requests"] for r in runs),
        "repeats": max(c["n"] for c in result["cells"]),
        "slo_ttft_s": slo_ttft, "slo_tpot_s": slo_tpot, "hardware": args.hardware,
        "policies": list(POLICIES),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1, allow_nan=False))
    print(f"wrote {args.out}: {len(runs)} runs, {len(result['cells'])} cells")


if __name__ == "__main__":
    main()
