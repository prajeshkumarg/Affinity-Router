"""Create report figures for the Affinity Router grid."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.switch_backend("Agg")

POLICIES = ("static", "least_loaded", "affinity")
MIXES = ("50_50", "70_30", "90_10")
POLICY_COLORS = {
    "static": "#4c78a8",
    "least_loaded": "#f58518",
    "affinity": "#54a24b",
}
REPLICA_COLORS = ("#4c78a8", "#f58518")


def _save(fig: plt.Figure, output_dir: Path, name: str) -> None:
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(output_dir / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(output_dir / f"{name}.pdf", dpi=200, bbox_inches="tight")
    plt.close(fig)


def _mix_axes():
    return plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)


def _available_rates(frame: pd.DataFrame) -> list[float]:
    if frame.empty or "rate" not in frame:
        return []
    return sorted(pd.to_numeric(frame["rate"], errors="coerce").dropna().unique())


def _plot_policy_lines(
    axes,
    across: pd.DataFrame,
    metric: str,
    ylabel: str,
    title: str,
    bounded: bool = False,
) -> None:
    fig = axes[0].figure
    for axis, mix in zip(axes, MIXES, strict=True):
        subset = across.loc[across["mix"].eq(mix)] if not across.empty else across
        for policy in POLICIES:
            policy_data = subset.loc[subset["policy"].eq(policy)].sort_values("rate")
            if policy_data.empty:
                continue
            axis.errorbar(
                policy_data["rate"],
                policy_data[f"{metric}_mean"],
                yerr=policy_data[f"{metric}_ci"],
                label=policy,
                color=POLICY_COLORS[policy],
                marker="o",
                capsize=3,
            )
        axis.set_title(mix.replace("_", ":"))
        axis.set_xlabel("Offered rate (sessions/s)")
        axis.grid(True, alpha=0.25)
        if bounded:
            axis.set_ylim(0, 1)
    axes[0].set_ylabel(ylabel)
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        axes[0].legend(handles, labels, frameon=False)
    fig.suptitle(title)


def plot_results(
    across: pd.DataFrame,
    crossover_df: pd.DataFrame,
    replica_df: pd.DataFrame,
    metric_df: pd.DataFrame,
    output_dir: str | Path,
    slo_ttft: float,
) -> list[Path]:
    """Save all six figures as PNG and PDF, returning the PNG paths."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    generated = []

    fig, axes = _mix_axes()
    _plot_policy_lines(
        axes, across, "slo_attainment", "SLO attainment", "SLO attainment vs. offered rate",
        bounded=True,
    )
    _save(fig, output_dir, "slo_attainment_vs_rate")
    generated.append(output_dir / "slo_attainment_vs_rate.png")

    fig, axes = _mix_axes()
    _plot_policy_lines(
        axes, across, "goodput_rps", "Goodput (requests/s)", "Goodput vs. offered rate"
    )
    _save(fig, output_dir, "goodput_vs_rate")
    generated.append(output_dir / "goodput_vs_rate.png")

    fig, axes = _mix_axes()
    for axis, mix in zip(axes, MIXES, strict=True):
        subset = crossover_df.loc[crossover_df["mix"].eq(mix)]
        if not subset.empty:
            subset = subset.sort_values("rate")
            axis.errorbar(
                subset["rate"],
                subset["delta_attainment"],
                yerr=subset["delta_attainment_ci"],
                color=POLICY_COLORS["affinity"],
                marker="o",
                capsize=3,
            )
        axis.axhline(0, color="black", linewidth=1)
        axis.set_title(mix.replace("_", ":"))
        axis.set_xlabel("Offered rate (sessions/s)")
        axis.grid(True, alpha=0.25)
    axes[0].set_ylabel("Affinity − static SLO attainment")
    fig.suptitle("Affinity crossover in SLO attainment")
    _save(fig, output_dir, "crossover")
    generated.append(output_dir / "crossover.png")

    fig, axes = _mix_axes()
    rates = _available_rates(across)
    selected_rates = rates[-2:]
    width = 0.8 / max(len(POLICIES), 1)
    for axis, mix in zip(axes, MIXES, strict=True):
        subset = across.loc[across["mix"].eq(mix) & across["rate"].isin(selected_rates)]
        positions = np.arange(len(selected_rates), dtype=float)
        for index, policy in enumerate(POLICIES):
            policy_data = subset.loc[subset["policy"].eq(policy)].set_index("rate")
            values = [
                policy_data.loc[rate, "cache_hit_rate_mean"]
                if rate in policy_data.index
                else np.nan
                for rate in selected_rates
            ]
            errors = [
                policy_data.loc[rate, "cache_hit_rate_ci"]
                if rate in policy_data.index
                else np.nan
                for rate in selected_rates
            ]
            axis.bar(
                positions + (index - (len(POLICIES) - 1) / 2) * width,
                values,
                width,
                yerr=errors,
                label=policy,
                color=POLICY_COLORS[policy],
                capsize=2,
            )
        axis.set_xticks(positions)
        axis.set_xticklabels([f"{rate:g}" for rate in selected_rates])
        axis.set_title(mix.replace("_", ":"))
        axis.set_xlabel("Offered rate (sessions/s)")
        axis.grid(True, axis="y", alpha=0.25)
    axes[0].set_ylabel("Prefix-cache hit rate")
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        axes[0].legend(handles, labels, frameon=False)
    fig.suptitle("Prefix-cache hit rate at the two highest rates")
    _save(fig, output_dir, "cache_hit_rate")
    generated.append(output_dir / "cache_hit_rate.png")

    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex="col")
    for row, metric in enumerate(("ttft_p95", "ttft_p99")):
        for column, mix in enumerate(MIXES):
            axis = axes[row, column]
            subset = across.loc[across["mix"].eq(mix)] if not across.empty else across
            for policy in POLICIES:
                policy_data = subset.loc[subset["policy"].eq(policy)].sort_values("rate")
                if policy_data.empty:
                    continue
                axis.errorbar(
                    policy_data["rate"],
                    policy_data[f"{metric}_mean"],
                    yerr=policy_data[f"{metric}_ci"],
                    color=POLICY_COLORS[policy],
                    marker="o",
                    capsize=3,
                    label=policy,
                )
            axis.axhline(slo_ttft, color="black", linestyle="--", linewidth=1)
            axis.set_title(mix.replace("_", ":"))
            axis.grid(True, alpha=0.25)
            if row == 1:
                axis.set_xlabel("Offered rate (sessions/s)")
            if column == 0:
                axis.set_ylabel(f"{metric.upper()} (s)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        axes[0, 0].legend(handles, labels, frameon=False)
    fig.suptitle("TTFT tail latency vs. offered rate")
    _save(fig, output_dir, "ttft_tail")
    generated.append(output_dir / "ttft_tail.png")

    mix_data = across.loc[across["mix"].eq("50_50")] if not across.empty else across
    mix_rates = _available_rates(mix_data)
    highest_rate = mix_rates[-1] if mix_rates else None
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    work = replica_df.loc[
        replica_df["mix"].eq("50_50")
        & replica_df["domain"].eq("all")
        & replica_df["rate"].eq(highest_rate)
    ] if highest_rate is not None and not replica_df.empty else replica_df.iloc[0:0]
    positions = np.arange(len(POLICIES), dtype=float)
    work_shares = {0: [], 1: []}
    for policy in POLICIES:
        policy_work = work.loc[work["policy"].eq(policy)].pivot(
            index="run", columns="replica", values="work_tokens"
        )
        work0 = policy_work.get(0, pd.Series(dtype=float)).fillna(0)
        work1 = policy_work.get(1, pd.Series(dtype=float)).fillna(0)
        total = work0 + work1
        share0 = (work0 / total.replace(0, np.nan)).mean()
        share1 = (work1 / total.replace(0, np.nan)).mean()
        work_shares[0].append(float(share0) if pd.notna(share0) else 0.0)
        work_shares[1].append(float(share1) if pd.notna(share1) else 0.0)

    for replica in (0, 1):
        axes[0].bar(
            positions,
            work_shares[replica],
            bottom=work_shares[0] if replica == 1 else None,
            label=f"Replica {replica}",
            color=REPLICA_COLORS[replica],
        )
    axes[0].set_xticks(positions)
    axes[0].set_xticklabels(POLICIES)
    axes[0].set_ylabel("Share of token work")
    axes[0].set_ylim(0, 1)
    axes[0].set_title(
        f"Replica work share, 50:50 at {highest_rate:g}/s"
        if highest_rate is not None
        else "Replica work share, 50:50"
    )
    axes[0].legend(frameon=False)
    axes[0].grid(True, axis="y", alpha=0.25)

    running = metric_df.loc[
        metric_df["mix"].eq("50_50") & metric_df["rate"].eq(highest_rate)
    ] if highest_rate is not None and not metric_df.empty else metric_df.iloc[0:0]
    width = 0.35
    for replica in (0, 1):
        means = []
        for policy in POLICIES:
            values = running.loc[
                running["policy"].eq(policy) & running["replica"].eq(replica),
                "running_mean",
            ]
            means.append(float(values.mean()) if not values.empty else np.nan)
        axes[1].bar(
            positions + (replica - 0.5) * width,
            means,
            width,
            label=f"Replica {replica}",
            color=REPLICA_COLORS[replica],
        )
    axes[1].set_xticks(positions)
    axes[1].set_xticklabels(POLICIES)
    axes[1].set_ylabel("Mean running requests")
    axes[1].set_title("Mean running requests by replica")
    axes[1].legend(frameon=False)
    axes[1].grid(True, axis="y", alpha=0.25)
    fig.suptitle("Replica work imbalance and serving load at the highest rate")
    _save(fig, output_dir, "replica_imbalance")
    generated.append(output_dir / "replica_imbalance.png")

    return generated
