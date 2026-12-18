"""Estimate a replica's KV-cache capacity (tokens) from measured runs.

At each metrics scrape, vLLM reports kv_cache_usage (fraction of KV blocks held by running
requests). The tokens held at that moment are reconstructed from requests.jsonl (prompt plus tokens
generated so far, for requests between first token and last token on that replica).
capacity = held tokens / usage, using scrapes with usage >= 0.2.

Usage:
    python -m sim.kv_capacity artifacts/runs_1gpu
"""
from __future__ import annotations

import glob
import json
import os
import sys

import pandas as pd


def estimate(root: str) -> pd.Series:
    est = []
    for d in sorted(glob.glob(os.path.join(root, "*", ""))):
        req = pd.read_json(os.path.join(d, "requests.jsonl"), lines=True)
        req = req[req.status == "ok"].copy()
        req["replica"] = pd.to_numeric(req.replica, errors="coerce").fillna(0).astype(int)
        for line in open(os.path.join(d, "metrics.jsonl")):
            m = json.loads(line); v = m["values"]
            if not v or v["kv_cache_usage"] < 0.2:
                continue
            t = m["t"]
            r = req[(req.replica == m["replica"]) & (req.t_first <= t) & (req.t_done > t)]
            gen = ((t - r.t_first) / r.tpot_s.fillna(0.02).clip(lower=0.005)).clip(upper=r.output_tokens)
            est.append((r.prompt_tokens + gen).sum() / v["kv_cache_usage"])
    return pd.Series(est)


if __name__ == "__main__":
    s = estimate(sys.argv[1] if len(sys.argv) > 1 else "artifacts/runs_1gpu")
    print(s.describe().round(0))
