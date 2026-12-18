"""Python wrapper around engine.c: builds it once, runs simulations, computes the same metrics as
bench/summary.py (SLO attainment over measure-phase requests, cache hit rate, TTFT/TPOT medians).
"""
from __future__ import annotations

import ctypes
import os
import subprocess
from dataclasses import asdict, dataclass, replace

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
POLICIES = {"static": 0, "least_loaded": 1, "affinity": 2, "affinity_p2c": 3}
SLO_TTFT, SLO_TPOT = 0.3, 0.0471          # configs/grid.yaml


@dataclass(frozen=True)
class GpuModel:
    """Per-replica cost model; fitted by sim.calibrate on the measured single-GPU runs."""
    c0: float = 0.0150        # fixed step time (s)
    c_tok: float = 5.5e-5     # per scheduled token (s)
    c_ctx: float = 1.0e-4     # per 1000 context tokens of decoding requests (s)
    overhead: float = 0.035   # fixed per-request latency outside the GPU (HTTP, router, tokenize)
    kv_tokens: float = 140000 # KV-cache capacity per replica (tokens)
    budget: int = 2048        # max tokens scheduled per step (chunked prefill)
    max_seqs: int = 256


@dataclass(frozen=True)
class Run:
    n_gpu: int = 2
    policy: str = "affinity"
    rate: float = 1.0          # session arrivals per second (whole cluster)
    theta: int = 4
    n_fin_pool: int = 1        # static: number of replicas serving finance
    seed: int = 0
    warmup: float = 30.0
    duration: float = 240.0
    drain: float = 60.0
    think_mean: float = 1.0
    req_timeout: float = 180.0


def _lib():
    so = os.path.join(HERE, "_engine.so")
    src = os.path.join(HERE, "engine.c")
    if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(src):
        subprocess.check_call(["gcc", "-O3", "-march=native", "-shared", "-fPIC", "-o", so, src, "-lm"])
    lib = ctypes.CDLL(so)
    lib.simulate.restype = ctypes.c_int
    return lib


_LIB = None


class Sessions:
    """Session arrays in the order sessions will arrive."""

    def __init__(self, cat: pd.DataFrame):
        cat = cat.sort_values(["sid", "turn"])
        self.frame = cat
        first = cat.groupby("sid", sort=False).head(1)
        self.n = len(first)
        self.nturns = cat.groupby("sid", sort=False).size().to_numpy(np.int32)
        self.off = np.concatenate([[0], np.cumsum(self.nturns)[:-1]]).astype(np.int32)
        self.dom = (first.domain.to_numpy() == "coding").astype(np.int32)
        self.append = first["append"].to_numpy(np.int32)
        self.P = cat.prompt.to_numpy(np.int32)
        self.O = cat.output.to_numpy(np.int32)
        self.C = cat.cached_ideal.to_numpy(np.int32)
        self.domain_name = np.where(self.dom == 1, "coding", "finance")


def load_catalog(path: str | None = None) -> pd.DataFrame:
    return pd.read_csv(path or os.path.join(HERE, "data", "catalog.csv"))


def trace_sessions(cat: pd.DataFrame, mix: str, min_sessions: int = 1500) -> Sessions:
    """The mix's trace sessions in trace order (what the measured runs replayed). The catalogue only
    has sessions some run actually reached, so the list is padded with resampled sessions of the
    same mix up to min_sessions (only the highest-rate runs ever use the padding)."""
    c = cat[cat.mix == mix].copy()
    order = {s: i for i, s in enumerate(sorted(c.session_id.unique()))}
    c["sid"] = c.session_id.map(order)
    n = len(order)
    if n < min_sessions:
        pad = sampled_sessions(cat, mix, min_sessions - n, seed=99)
        extra = pad.frame.copy(); extra["sid"] += n
        c = pd.concat([c, extra], ignore_index=True)
    return Sessions(c)


def sampled_sessions(cat: pd.DataFrame, mix: str, n: int, seed: int, fin_share: float | None = None) -> Sessions:
    """n sessions drawn with replacement from the mix's catalogue (for clusters larger than 2 GPUs).
    The finance share follows the mix name (e.g. 10_90 -> 10%) unless fin_share is given."""
    c = cat[cat.mix == mix].sort_values(["session_id", "turn"])
    fin_share = int(mix.split("_")[0]) / 100 if fin_share is None else fin_share
    rng = np.random.default_rng(seed + 12345)
    first = c.groupby("session_id", sort=False).head(1)
    starts = np.flatnonzero(c.turn.to_numpy() == 0)
    lengths = np.diff(np.append(starts, len(c)))
    fin = first.domain.to_numpy() == "finance"
    pools = {True: np.flatnonzero(fin), False: np.flatnonzero(~fin)}
    is_fin = rng.random(n) < fin_share
    pick = np.empty(n, np.int64)
    for f in (True, False):
        k = int((is_fin == f).sum())
        if k:
            pick[is_fin == f] = rng.choice(pools[f], size=k)
    rows = np.concatenate([np.arange(starts[i], starts[i] + lengths[i]) for i in pick])
    out = c.iloc[rows].copy()
    out["sid"] = np.repeat(np.arange(n), lengths[pick])
    return Sessions(out)


def simulate(sess: Sessions, run: Run, gpu: GpuModel = GpuModel()) -> pd.DataFrame:
    global _LIB
    if _LIB is None:
        _LIB = _lib()
    max_req = int(sess.nturns.sum()) + 16
    dp = np.array([gpu.c0, gpu.c_tok, gpu.c_ctx, gpu.overhead, gpu.kv_tokens, run.rate, run.warmup,
                   run.duration, run.drain, run.think_mean, run.req_timeout], np.float64)
    ip = np.array([run.n_gpu, POLICIES[run.policy], run.theta, gpu.budget, gpu.max_seqs,
                   run.n_fin_pool, run.seed], np.int32)
    oi = np.zeros(max_req * 6, np.int32)
    od = np.zeros(max_req * 3, np.float64)
    ptr = lambda a: a.ctypes.data_as(ctypes.c_void_p)
    n = _LIB.simulate(ptr(dp), ptr(ip), ctypes.c_int(sess.n), ptr(sess.off), ptr(sess.nturns),
                      ptr(sess.dom), ptr(sess.append), ptr(sess.P), ptr(sess.O), ptr(sess.C),
                      ctypes.c_int(64), ctypes.c_int(0), ctypes.c_int(max_req), ptr(oi), ptr(od))
    if n < 0:
        raise RuntimeError("session list ran out; pass more sessions")
    oi = oi[: n * 6].reshape(n, 6); od = od[: n * 3].reshape(n, 3)
    df = pd.DataFrame({
        "sess": oi[:, 0], "turn": oi[:, 1], "replica": oi[:, 2], "prompt_tokens": oi[:, 3],
        "cached_tokens": oi[:, 4], "status": np.where(oi[:, 5] // 100000 == 1, "ok", "timeout"),
        "output_tokens": oi[:, 5] % 100000, "t_send": od[:, 0], "t_first": od[:, 1], "t_done": od[:, 2],
    })
    df["domain"] = sess.domain_name[df.sess.to_numpy()]
    df["ttft_s"] = df.t_first - df.t_send
    df["tpot_s"] = np.where(df.output_tokens > 1, (df.t_done - df.t_first) / (df.output_tokens - 1).clip(lower=1), np.nan)
    end = run.warmup + run.duration
    df["phase"] = np.where(df.t_send < run.warmup, "warmup", np.where(df.t_send < end, "measure", "drain"))
    return df


def metrics(df: pd.DataFrame, slo_ttft: float = SLO_TTFT, slo_tpot: float = SLO_TPOT) -> dict:
    m = df[df.phase == "measure"]
    ok = m[m.status == "ok"]
    good = (m.status == "ok") & (m.ttft_s <= slo_ttft) & (m.tpot_s.isna() | (m.tpot_s <= slo_tpot))
    follow = ok[ok.turn > 0]
    return {
        "requests": len(m),
        "attainment": float(good.mean()) if len(m) else np.nan,
        "timeouts": int((m.status != "ok").sum()),
        "cache_hit": float(ok.cached_tokens.sum() / max(ok.prompt_tokens.sum(), 1)),
        "ttft_p50": float(ok.ttft_s.median()), "ttft_p95": float(ok.ttft_s.quantile(0.95)),
        "tpot_p50": float(ok.tpot_s.median()),
        "moved": float((follow.replica.to_numpy() != _prev_replica(df, follow)).mean()) if len(follow) else 0.0,
    }


def _prev_replica(df: pd.DataFrame, follow: pd.DataFrame) -> np.ndarray:
    key = df.set_index(["sess", "turn"]).replica
    idx = list(zip(follow.sess, follow.turn - 1))
    return key.reindex(idx).to_numpy()
