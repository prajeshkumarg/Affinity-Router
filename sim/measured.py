"""Measured per-cell metrics from the real run folders (the targets for calibration and validation).

Usage:
    python -m sim.measured artifacts/runs artifacts/runs_1gpu --out sim/data/measured.csv
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from sim.catalog import load_requests
from sim.engine import metrics


def table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (n, pol, mix, rate, rep), d in df.groupby(["n_gpu", "policy", "mix", "rate", "rep"]):
        d = d.assign(replica=pd.to_numeric(d.replica, errors="coerce"), sess=d.session_id)
        m = metrics(d)
        rows.append({"n_gpu": n, "policy": pol, "mix": mix, "rate": rate, "rep": rep, **m})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--out", default="sim/data/measured.csv")
    a = ap.parse_args()
    t = table(load_requests(a.roots))
    t.to_csv(a.out, index=False)
    print(t.groupby(["n_gpu", "policy"]).size())


if __name__ == "__main__":
    main()
