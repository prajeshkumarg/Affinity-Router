"""Fit the per-replica cost model (sim.engine.GpuModel) to the measured single-GPU runs only.

The 2-GPU runs (all three routing policies) are held out and used by sim.validate to check the
fitted simulator before it is used for larger clusters.

Usage:
    python -m sim.calibrate --out sim/data/gpu_model.json
"""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, replace

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from sim.engine import HERE, GpuModel, Run, load_catalog, metrics, simulate, trace_sessions

SEEDS = (0, 1, 2, 3)
NAMES = ("c0", "c_tok", "c_ctx", "overhead")
SCALE = np.array([0.01, 5e-5, 1e-4, 0.03])   # optimise in units of these
# KV capacity is measured, not fitted: vLLM's kv_cache_usage on the 1-GPU runs against the tokens
# held by decoding requests at each scrape gives 168k tokens per replica (IQR 166k-170k; sim.kv_capacity).
KV_TOKENS = 168_000


def sim_cell(cat, gpu: GpuModel, n_gpu: int, policy: str, mix: str, rate: float, seeds=SEEDS) -> dict:
    sess = trace_sessions(cat, mix)
    ms = [metrics(simulate(sess, Run(n_gpu=n_gpu, policy=policy, rate=rate, seed=s), gpu)) for s in seeds]
    return {k: float(np.nanmean([m[k] for m in ms])) for k in ms[0]}


def loss(gpu: GpuModel, cat, target: pd.DataFrame) -> float:
    err = 0.0
    for _, r in target.iterrows():
        s = sim_cell(cat, gpu, int(r.n_gpu), r.policy, r.mix, r.rate)
        err += ((s["attainment"] - r.attainment) / 0.02) ** 2
        err += (np.log(s["ttft_p50"] / r.ttft_p50) / 0.10) ** 2
        err += (np.log(s["tpot_p50"] / r.tpot_p50) / 0.05) ** 2
        err += ((s["cache_hit"] - r.cache_hit) / 0.02) ** 2
    return err / len(target)


def fit(cat, target, budget: int, x0=None) -> tuple[GpuModel, float]:
    base = GpuModel(budget=budget, kv_tokens=KV_TOKENS)
    x0 = np.array([getattr(base, n) for n in NAMES]) / SCALE if x0 is None else x0

    def f(x):
        if np.any(x <= 0):
            return 1e9
        g = replace(base, **{n: float(v) for n, v in zip(NAMES, x * SCALE)})
        return loss(g, cat, target)

    res = minimize(f, x0, method="Nelder-Mead", options={"maxiter": 250, "xatol": 1e-3, "fatol": 1e-3})
    g = replace(base, **{n: float(v) for n, v in zip(NAMES, res.x * SCALE)})
    return g, float(res.fun)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--measured", default=os.path.join(HERE, "data", "measured.csv"))
    ap.add_argument("--out", default=os.path.join(HERE, "data", "gpu_model.json"))
    ap.add_argument("--budgets", type=int, nargs="*", default=[2048, 4096, 8192])
    a = ap.parse_args()
    cat = load_catalog()
    m = pd.read_csv(a.measured)
    target = m[m.n_gpu == 1].groupby(["n_gpu", "policy", "mix", "rate"], as_index=False).mean(numeric_only=True)
    best = None
    for budget in a.budgets:
        g, l = fit(cat, target, budget)
        print(f"budget {budget}: loss {l:.3f} {asdict(g)}", flush=True)
        json.dump({"gpu_model": asdict(g), "loss": l}, open(f"{a.out}.budget{budget}", "w"), indent=2)
        if best is None or l < best[1]:
            best = (g, l)
    g, l = best
    json.dump({"gpu_model": asdict(g), "loss": l, "fitted_on": "1-GPU runs (18 cells x 3 repeats); kv_tokens measured from vLLM metrics"},
              open(a.out, "w"), indent=2)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
