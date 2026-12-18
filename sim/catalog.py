"""Build the session catalogue the simulator replays, from measured run folders.

For every session of every mix trace: its domain, whether history is appended (coding) or replaced
(finance), and per turn the prompt tokens, output tokens and the cached tokens it got when its
previous turn ran on the same replica (the best case, max over all runs). Token counts are
deterministic across runs for ~75% of turns (greedy decoding); we take the median.

Usage:
    python -m sim.catalog artifacts/runs artifacts/runs_1gpu --out sim/data/catalog.csv
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import pandas as pd


def load_requests(roots: list[str]) -> pd.DataFrame:
    frames = []
    for root in roots:
        for d in sorted(glob.glob(os.path.join(root, "*", ""))):
            cfg = json.load(open(os.path.join(d, "config.json")))
            df = pd.read_json(os.path.join(d, "requests.jsonl"), lines=True)
            lab = cfg["labels"]
            df["run"] = os.path.basename(d.rstrip("/"))
            df["policy"], df["mix"] = lab["policy"], lab["mix"]
            df["rate"], df["rep"] = float(lab["rate"]), int(lab["repeat"])
            df["n_gpu"] = 1 if "1gpu" in root else 2
            frames.append(df)
    return pd.concat(frames, ignore_index=True)


def build(df: pd.DataFrame) -> pd.DataFrame:
    ok = df[df.status == "ok"]
    g = ok.groupby(["mix", "session_id", "turn"])
    cat = g.agg(
        domain=("domain", "first"),
        prompt=("prompt_tokens", "median"),
        output=("output_tokens", "median"),
        cached_ideal=("cached_tokens", "max"),
    ).reset_index()
    cat[["prompt", "output"]] = cat[["prompt", "output"]].round().astype(int)
    cat["cached_ideal"] = cat["cached_ideal"].fillna(0).astype(int)
    cat["append"] = (cat.domain == "coding").astype(int)
    # keep sessions whose turns are contiguous from 0 (drop any with gaps)
    n = cat.groupby(["mix", "session_id"]).turn.agg(["max", "count"])
    good = n[n["max"] + 1 == n["count"]].index
    cat = cat.set_index(["mix", "session_id"]).loc[good].reset_index()
    return cat.sort_values(["mix", "session_id", "turn"]).reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--out", default="sim/data/catalog.csv")
    a = ap.parse_args()
    cat = build(load_requests(a.roots))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    cat.to_csv(a.out, index=False)
    s = cat.groupby(["mix", "domain"]).session_id.nunique()
    print(f"wrote {a.out}: {len(cat)} turns\n{s}")


if __name__ == "__main__":
    main()
