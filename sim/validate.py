"""Check the calibrated simulator against the held-out 2-GPU measurements (all policies and mixes).

Writes sim/out/validation.csv (sim vs measured per cell) and figures/sim/validation.png.

Usage:
    python -m sim.validate
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from sim.calibrate import sim_cell
from sim.engine import HERE, GpuModel, load_catalog

REPO = os.path.dirname(HERE)


def load_gpu_model(path: str | None = None) -> GpuModel:
    return GpuModel(**json.load(open(path or os.path.join(HERE, "data", "gpu_model.json")))["gpu_model"])


def capacity(df: pd.DataFrame, col: str, level: float = 0.9) -> float:
    """Highest tested rate with attainment >= level (same rule as the measured capacity figure)."""
    ok = df[df[col] >= level]
    return float(ok.rate.max()) if len(ok) else 0.0


def main() -> None:
    cat = load_catalog(); gpu = load_gpu_model()
    meas = pd.read_csv(os.path.join(HERE, "data", "measured.csv"))
    cells = meas.groupby(["n_gpu", "policy", "mix", "rate"], as_index=False).mean(numeric_only=True)
    rows = []
    for _, r in cells.iterrows():
        s = sim_cell(cat, gpu, int(r.n_gpu), r.policy, r.mix, r.rate)
        rows.append({"n_gpu": r.n_gpu, "policy": r.policy, "mix": r.mix, "rate": r.rate,
                     "att_meas": r.attainment, "att_sim": s["attainment"],
                     "hit_meas": r.cache_hit, "hit_sim": s["cache_hit"],
                     "moved_meas": r.moved, "moved_sim": s["moved"],
                     "ttft50_meas": r.ttft_p50, "ttft50_sim": s["ttft_p50"]})
    v = pd.DataFrame(rows)
    os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
    v.to_csv(os.path.join(HERE, "out", "validation.csv"), index=False)

    two = v[v.n_gpu == 2]
    err = (two.att_sim - two.att_meas).abs()
    print(f"2-GPU held-out cells: {len(two)}; attainment |error| mean {err.mean():.3f}, median {err.median():.3f}, max {err.max():.3f}")
    print(f"cache hit |error| mean {(two.hit_sim - two.hit_meas).abs().mean():.3f}")
    caps = []
    for (pol, mix), d in two.groupby(["policy", "mix"]):
        caps.append({"mix": mix, "policy": pol, "cap_meas": capacity(d, "att_meas"), "cap_sim": capacity(d, "att_sim")})
    caps = pd.DataFrame(caps)
    caps.to_csv(os.path.join(HERE, "out", "validation_capacity.csv"), index=False)
    print(caps.pivot(index="mix", columns="policy", values=["cap_meas", "cap_sim"]).to_string())
    # does the simulator pick the same winner in each cell? (ignore near-ties under 2 points)
    w = []
    for (mix, rate), d in two.groupby(["mix", "rate"]):
        if len(d) < 3:
            continue
        dm, ds = d.set_index("policy").att_meas, d.set_index("policy").att_sim
        if dm.max() - dm.nlargest(2).iloc[-1] < 0.02:
            continue
        w.append(dm.idxmax() == ds.idxmax())
    print(f"same best policy in {sum(w)}/{len(w)} cells with a clear (>2 pt) measured winner")


if __name__ == "__main__":
    main()
