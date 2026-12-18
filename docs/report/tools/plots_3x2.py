"""Measured figures for the report in a 3 + 2 panel layout (legend in the sixth slot).

Usage (from docs/report/): python tools/plots_3x2.py <analysis-dir>
where <analysis-dir> is the output of `python -m analysis` (across_repeats.csv, per_run.csv, metric_load.csv).
"""
import sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

A = sys.argv[1] if len(sys.argv) > 1 else "analysis"
MIXES = ["10_90", "30_70", "50_50", "70_30", "90_10"]
COL = {"affinity": "#257DE0", "static": "#F47230", "least_loaded": "#00B894"}
NAME = {"affinity": "Affinity (shared pool)", "static": "Static split", "least_loaded": "Least-loaded (shared pool)"}
ORDER = ["affinity", "static", "least_loaded"]
plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold",
                     "axes.spines.top": False, "axes.spines.right": False})

def grid(ylabel):
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.6))
    axes = axes.ravel()
    for ax in axes[:5]:
        ax.grid(True, color="#e6e6e6", lw=0.8)
        ax.set_xlabel("offered load (new chats/s)")
    for i in (0, 3):
        axes[i].set_ylabel(ylabel)
    axes[5].axis("off")
    return fig, axes

def legend(fig, axes, handles, labels):
    axes[5].legend(handles, labels, loc="center", frameon=False, fontsize=12)
    fig.tight_layout(h_pad=2.0, w_pad=1.5)

ar = pd.read_csv(f"{A}/across_repeats.csv"); pr = pd.read_csv(f"{A}/per_run.csv")

# 1) SLO attainment
fig, axes = grid("SLO attainment")
for ax, mix in zip(axes, MIXES):
    for pol in ORDER:
        d = ar[(ar["mix"] == mix) & (ar.policy == pol)].sort_values("rate")
        ax.fill_between(d.rate, (d.slo_attainment_mean - d.slo_attainment_ci).clip(0, 1),
                        (d.slo_attainment_mean + d.slo_attainment_ci).clip(0, 1), color=COL[pol], alpha=0.15, lw=0)
        ax.plot(d.rate, d.slo_attainment_mean, "-o", color=COL[pol], lw=2, ms=4, label=NAME[pol])
        r = pr[(pr["mix"] == mix) & (pr.policy == pol)]
        ax.plot(r.rate, r.slo_attainment, ".", color=COL[pol], alpha=0.35, ms=3)
    ax.axhline(0.9, color="#888", ls=":", lw=1)
    ax.set_ylim(0, 1.02); ax.set_title(f"Mix {mix.replace('_', ':')} (finance:coding)")
h, l = axes[0].get_legend_handles_labels()
h.append(plt.Line2D([], [], color="#888", ls=":")); l.append("90% SLO attainment")
legend(fig, axes, h, l)
fig.savefig("fig/r_attainment.png", dpi=170, bbox_inches="tight"); plt.close(fig)

# 2) Requests on each GPU (running + queued)
ml = pd.read_csv(f"{A}/metric_load.csv")
ml["load"] = ml.running_mean + ml.waiting_mean
g = ml.groupby(["policy", "mix", "rate", "replica"], as_index=False).load.mean()
fig, axes = grid("requests on GPU (running + queued)")
for ax, mix in zip(axes, MIXES):
    for pol, lab in (("static", ("GPU 0 (finance)", "GPU 1 (coding)")), ("affinity", ("GPU 0", "GPU 1"))):
        for rep, ls in ((0, "-"), (1, "--")):
            d = g[(g["mix"] == mix) & (g.policy == pol) & (g.replica == rep)].sort_values("rate")
            ax.plot(d.rate, d.load.clip(lower=1e-2), ls, marker="o", ms=4, lw=2, color=COL[pol],
                    label=f"{'Static split' if pol == 'static' else 'Affinity'} · {lab[rep]}")
    ax.set_yscale("log"); ax.set_title(f"Mix {mix.replace('_', ':')}")
    from matplotlib.ticker import FuncFormatter, NullFormatter
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())
h, l = axes[0].get_legend_handles_labels()
legend(fig, axes, h, l)
fig.savefig("fig/r_replica_load.png", dpi=170, bbox_inches="tight"); plt.close(fig)

# 3) Prefix-cache reuse
fig, axes = grid("prompt tokens served from cache")
for ax, mix in zip(axes, MIXES):
    for pol in ORDER:
        d = ar[(ar["mix"] == mix) & (ar.policy == pol)].sort_values("rate")
        ax.fill_between(d.rate, d.cache_hit_rate_mean - d.cache_hit_rate_ci, d.cache_hit_rate_mean + d.cache_hit_rate_ci,
                        color=COL[pol], alpha=0.15, lw=0)
        ax.plot(d.rate, d.cache_hit_rate_mean, "-o", color=COL[pol], lw=2, ms=4, label=NAME[pol])
    ax.set_ylim(0, 1); ax.set_title(f"Mix {mix.replace('_', ':')}")
h, l = axes[0].get_legend_handles_labels()
legend(fig, axes, h, l)
fig.savefig("fig/r_cache.png", dpi=170, bbox_inches="tight"); plt.close(fig)
print("ok")
