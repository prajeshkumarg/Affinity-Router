"""Scaling study: how do the routing policies compare as the cluster grows from 2 to 400 GPUs?

Uses the simulator calibrated on 1-GPU runs and validated on the 2-GPU runs (sim.validate).
Every cell keeps the measured experiment's traffic model (Poisson sessions, closed-loop turns,
30 s warmup / 240 s measure / 60 s drain) and SLO; the offered load is scaled per GPU.

Policies
  static_even   finance and coding pools of equal size (what a 50:50 plan would give); inside a
                pool, the affinity rule. At N=2 this is exactly the measured static router.
  static_sized  pools sized to the actual mix by each domain's GPU demand (an oracle plan).
  least_loaded  global least-loaded, as measured.
  affinity      the measured affinity rule (theta = 4) over all N replicas.
  affinity_p2c  affinity that only looks at the sticky replica and one random other
                (power of two choices), for routers that cannot scan every replica.

Capacity = highest offered load per GPU (sessions/s/GPU) with SLO attainment >= 90%.

Usage:
    python -m sim.scale --out sim/out/scale.csv
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd

from sim.engine import HERE, Run, load_catalog, metrics, sampled_sessions, simulate
from sim.validate import load_gpu_model

N_GPUS = (2, 4, 8, 16, 32, 64, 128, 256, 400)
MIXES = ("10_90", "30_70", "50_50", "70_30", "90_10")
POLICIES = ("static_even", "static_sized", "least_loaded", "affinity", "affinity_p2c")
RATES = tuple(round(0.1 * k, 1) for k in range(2, 31))      # sessions/s per GPU


def domain_capacity(cat, gpu, seeds=(0, 1)) -> dict[str, float]:
    """Sessions/s one GPU sustains at >= 90% attainment for pure finance and pure coding traffic."""
    out = {}
    for dom, share in (("finance", 1.0), ("coding", 0.0)):
        best = 0.0
        for rate in RATES:
            sess = sampled_sessions(cat, "50_50", int(rate * 300) + 200, 7, fin_share=share)
            att = np.mean([metrics(simulate(sess, Run(n_gpu=1, policy="least_loaded", rate=rate, seed=s), gpu))["attainment"] for s in seeds])
            if att >= 0.9:
                best = rate
            else:
                break
        out[dom] = best
    return out


def pools(policy: str, n: int, mix: str, cap: dict[str, float]) -> int:
    fin = int(mix.split("_")[0]) / 100
    if policy == "static_even":
        share = 0.5
    else:  # demand share: sessions of a domain / sessions that domain's GPU can sustain
        df, dc = fin / cap["finance"], (1 - fin) / cap["coding"]
        share = df / (df + dc)
    return int(min(max(round(n * share), 1), n - 1))


def run_cell(cat, gpu, n, mix, policy, rate_per_gpu, seed, cap) -> dict:
    rate = rate_per_gpu * n
    sess = sampled_sessions(cat, mix, int(rate * 280 * 1.1) + 100, seed)
    base = policy if not policy.startswith("static") else "static"
    nf = pools(policy, n, mix, cap) if base == "static" else 1
    m = metrics(simulate(sess, Run(n_gpu=n, policy=base, rate=rate, seed=seed, n_fin_pool=nf), gpu))
    return {"n_gpu": n, "mix": mix, "policy": policy, "rate_per_gpu": rate_per_gpu, "seed": seed,
            "n_fin_pool": nf if base == "static" else None, **m}


def fixed_load(cat, gpu, cap, out: str, mix: str = "50_50", rate: float = 0.4) -> None:
    """Every policy at one moderate load across cluster sizes: cache reuse and moves vs N."""
    rows = [run_cell(cat, gpu, n, mix, pol, rate, 0, cap) for n in N_GPUS for pol in POLICIES]
    pd.DataFrame(rows).to_csv(out, index=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "out", "scale.csv"))
    ap.add_argument("--n", type=int, nargs="*", default=list(N_GPUS))
    ap.add_argument("--mixes", nargs="*", default=list(MIXES))
    ap.add_argument("--policies", nargs="*", default=list(POLICIES))
    ap.add_argument("--fixed-load", action="store_true", help="only the fixed-load sweep (sim/out/scale_fixed.csv)")
    a = ap.parse_args()
    cat = load_catalog(); gpu = load_gpu_model()
    cap = domain_capacity(cat, gpu)
    print("per-domain 1-GPU capacity (sessions/s):", cap, flush=True)
    if a.fixed_load:
        fixed_load(cat, gpu, cap, os.path.join(HERE, "out", "scale_fixed.csv"))
        return
    done = pd.read_csv(a.out) if os.path.exists(a.out) else pd.DataFrame()
    have = set(map(tuple, done[["n_gpu", "mix", "policy", "rate_per_gpu", "seed"]].values.tolist())) if len(done) else set()
    rows = []
    for n in a.n:
        seeds = (0, 1) if n <= 16 else (0,)    # big clusters average over many more requests
        for mix in a.mixes:
            for pol in a.policies:
                t0 = time.time(); fails = 0
                for r in RATES:                  # scan load upward until attainment stays below 90%
                    atts = []
                    for s in seeds:
                        key = (n, mix, pol, r, s)
                        if key in have:
                            row = done[(done.n_gpu == n) & (done["mix"] == mix) & (done.policy == pol)
                                       & (done.rate_per_gpu == r) & (done.seed == s)].iloc[0].to_dict()
                        else:
                            row = run_cell(cat, gpu, n, mix, pol, r, s, cap); rows.append(row)
                        atts.append(row["attainment"])
                    fails = fails + 1 if np.mean(atts) < 0.9 else 0
                    if fails >= 2 or np.mean(atts) < 0.5:
                        break
                if rows:
                    pd.concat([done, pd.DataFrame(rows)]).to_csv(a.out, index=False)
                print(f"N={n:3d} {mix} {pol:13s} {time.time() - t0:6.1f}s", flush=True)


if __name__ == "__main__":
    main()
