"""Figures for the simulation study: figures/sim/*.png.

Usage:
    python -m sim.plots
"""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# same colours as the report's measured figures
POLICY_COLORS = {"affinity": "#257DE0", "static": "#F47230", "least_loaded": "#00B894"}
from sim.engine import HERE

REPO = os.path.dirname(HERE)
FIG = os.path.join(REPO, "figures", "sim")
OUT = os.path.join(HERE, "out")
MIX_LABEL = {m: m.replace("_", ":") for m in ("10_90", "30_70", "50_50", "70_30", "90_10")}
STYLE = {
    "static_even": dict(color=POLICY_COLORS["static"], ls="-", label="Domain pools, even split"),
    "static_sized": dict(color=POLICY_COLORS["static"], ls="--", label="Domain pools, sized to the mix"),
    "least_loaded": dict(color=POLICY_COLORS["least_loaded"], ls="-", label="Least-loaded"),
    "affinity": dict(color=POLICY_COLORS["affinity"], ls="-", label="Affinity (θ = 4)"),
    "affinity_p2c": dict(color=POLICY_COLORS["affinity"], ls=":", label="Affinity, two random choices"),
}
NAME = {"static": "Static split", "least_loaded": "Least-loaded", "affinity": "Affinity"}


def _style(ax):
    ax.grid(True, color="#e6e6e6", linewidth=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def validation() -> None:
    v = pd.read_csv(os.path.join(OUT, "validation.csv"))
    v = v[v.n_gpu == 2]
    mixes = sorted(v["mix"].unique())
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    axes = axes.ravel()
    for ax, mix in zip(axes, mixes):
        for pol in ("static", "least_loaded", "affinity"):
            d = v[(v["mix"] == mix) & (v.policy == pol)].sort_values("rate")
            c = POLICY_COLORS[pol]
            ax.plot(d.rate, d.att_meas, "-o", color=c, lw=2, ms=4, label=f"{NAME[pol]}, measured")
            ax.plot(d.rate, d.att_sim, "--", color=c, lw=1.5, label=f"{NAME[pol]}, simulated")
        ax.axhline(0.9, color="#888", lw=0.8, ls=":")
        ax.set_title(f"mix {MIX_LABEL[mix]}", fontsize=10)
        ax.set_xlabel("offered load (new sessions/s)")
        ax.set_ylim(0, 1.02); _style(ax)
    for i in (0, 3):
        axes[i].set_ylabel("SLO attainment")
    axes[5].axis("off")
    h, l = axes[0].get_legend_handles_labels()
    axes[5].legend(h, l, loc="center", fontsize=10, frameon=False)
    fig.suptitle("Simulator vs measured, 2× A100 (held out from calibration)", fontsize=12)
    fig.tight_layout(h_pad=2.0); fig.savefig(os.path.join(FIG, "validation.png"), dpi=150, bbox_inches="tight"); plt.close(fig)


def capacity_table(s: pd.DataFrame) -> pd.DataFrame:
    g = s.groupby(["n_gpu", "mix", "policy", "rate_per_gpu"], as_index=False).mean(numeric_only=True)
    rows = []
    for (n, mix, pol), d in g.groupby(["n_gpu", "mix", "policy"]):
        d = d.sort_values("rate_per_gpu")
        ok = d[d.attainment >= 0.9]
        # highest load before the first failure (attainment is monotone up to noise)
        first_fail = d[d.attainment < 0.9].rate_per_gpu.min()
        ok = ok[ok.rate_per_gpu < first_fail] if pd.notna(first_fail) else ok
        cap = float(ok.rate_per_gpu.max()) if len(ok) else 0.0
        at = d[d.rate_per_gpu == cap]
        rows.append({"n_gpu": n, "mix": mix, "policy": pol, "capacity_per_gpu": cap,
                     "cache_hit_at_cap": float(at.cache_hit.iloc[0]) if len(at) else np.nan,
                     "moved_at_cap": float(at.moved.iloc[0]) if len(at) else np.nan})
    return pd.DataFrame(rows)


def scaling() -> None:
    s = pd.read_csv(os.path.join(OUT, "scale.csv"))
    cap = capacity_table(s)
    cap.to_csv(os.path.join(OUT, "scale_capacity.csv"), index=False)
    mixes = [m for m in MIX_LABEL if m in set(cap["mix"])]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    axes = axes.ravel()
    for ax, mix in zip(axes, mixes):
        for pol, st in STYLE.items():
            d = cap[(cap["mix"] == mix) & (cap.policy == pol)].sort_values("n_gpu")
            if len(d):
                ax.plot(d.n_gpu, d.capacity_per_gpu, marker="o", ms=3, lw=1.8, **st)
        ax.set_xscale("log", base=2); ax.set_xticks([2, 8, 32, 128, 400]); ax.set_xticklabels(["2", "8", "32", "128", "400"])
        ax.set_title(f"mix {MIX_LABEL[mix]}", fontsize=10); ax.set_xlabel("GPUs (simulated)"); _style(ax)
    for i in (0, 3):
        axes[i].set_ylabel("capacity per GPU\n(new sessions/s at ≥ 90% SLO)")
    axes[5].axis("off")
    h, l = axes[0].get_legend_handles_labels()
    axes[5].legend(h, l, loc="center", fontsize=10, frameon=False)
    fig.suptitle("Simulated: capacity per GPU as the cluster grows", fontsize=12)
    fig.tight_layout(h_pad=2.0); fig.savefig(os.path.join(FIG, "scale_capacity.png"), dpi=150, bbox_inches="tight"); plt.close(fig)

    # cache reuse and moves vs N at one moderate load, mix 50:50 (sim.scale --fixed-load)
    path = os.path.join(OUT, "scale_fixed.csv")
    if not os.path.exists(path):
        return
    d = pd.read_csv(path)
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
    for pol, st in STYLE.items():
        x = d[d.policy == pol].sort_values("n_gpu")
        if len(x):
            axes[0].plot(x.n_gpu, x.cache_hit, marker="o", ms=3, lw=1.8, **st)
            axes[1].plot(x.n_gpu, x.attainment, marker="o", ms=3, lw=1.8, **st)
    for ax, yl in zip(axes, ("prompt tokens served from cache", "SLO attainment")):
        ax.set_xscale("log", base=2); ax.set_xticks([2, 8, 32, 128, 400]); ax.set_xticklabels(["2", "8", "32", "128", "400"])
        ax.set_xlabel("GPUs (simulated)"); ax.set_ylabel(yl); _style(ax)
    axes[0].set_ylim(0, 1); axes[1].set_ylim(0, 1.02); axes[1].axhline(0.9, color="#888", lw=0.8, ls=":")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.12))
    fig.suptitle("Simulated, mix 50:50 at 0.4 new sessions/s per GPU", fontsize=11)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "scale_cache.png"), dpi=150, bbox_inches="tight"); plt.close(fig)


def main() -> None:
    os.makedirs(FIG, exist_ok=True)
    if os.path.exists(os.path.join(OUT, "validation.csv")):
        validation()
    if os.path.exists(os.path.join(OUT, "scale.csv")):
        scaling()
    print("figures in", FIG)


if __name__ == "__main__":
    main()
