"""Aggregate request and replica metrics for the benchmark grid."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

RUN_METRICS = (
    "n_requests",
    "n_ok",
    "slo_attainment",
    "goodput_rps",
    "cache_hit_rate",
    "ttft_p50",
    "ttft_p95",
    "ttft_p99",
    "tpot_p50",
    "tpot_p95",
    "error_rate",
)
RUN_KEYS = ("run", "policy", "mix", "rate", "repeat")
GROUP_KEYS = ("policy", "mix", "rate")


def _measure(frame: pd.DataFrame) -> pd.DataFrame:
    if "phase" in frame.columns:
        return frame.loc[frame["phase"].eq("measure")].copy()
    return frame.copy()


def _quantile(values: pd.Series, q: float) -> float:
    values = pd.to_numeric(values, errors="coerce").dropna()
    return float(values.quantile(q)) if not values.empty else np.nan


def per_run(
    df: pd.DataFrame,
    slo_ttft: float,
    slo_tpot: float,
    duration: float | None = None,
) -> pd.DataFrame:
    """Compute request quality and goodput once per run using measure requests only."""
    frame = _measure(df)
    result = []
    if frame.empty:
        return pd.DataFrame(columns=(*RUN_KEYS, "duration", *RUN_METRICS))

    for run_name, requests in frame.groupby("run", sort=True, dropna=False):
        requests = requests.copy()
        status_ok = requests["status"].eq("ok")
        ttft = pd.to_numeric(requests["ttft_s"], errors="coerce")
        tpot = pd.to_numeric(requests["tpot_s"], errors="coerce")
        good = status_ok & ttft.le(slo_ttft) & (tpot.isna() | tpot.le(slo_tpot))
        n_requests = len(requests)
        n_good = int(good.sum())

        if duration is not None:
            run_duration = float(duration)
        elif "duration" in requests and requests["duration"].notna().any():
            run_duration = float(requests["duration"].dropna().iloc[0])
        else:
            run_duration = 240.0

        ok_with_cache = requests.loc[
            status_ok & pd.to_numeric(requests["cached_tokens"], errors="coerce").notna()
        ]
        cached_tokens = pd.to_numeric(ok_with_cache["cached_tokens"], errors="coerce").sum()
        prompt_tokens = pd.to_numeric(ok_with_cache["prompt_tokens"], errors="coerce").sum()
        cache_hit_rate = (
            float(cached_tokens / prompt_tokens)
            if prompt_tokens > 0
            else np.nan
        )

        metadata = {key: requests[key].iloc[0] for key in RUN_KEYS if key in requests}
        metadata["run"] = run_name
        result.append(
            {
                **metadata,
                "duration": run_duration,
                "n_requests": n_requests,
                "n_ok": int(status_ok.sum()),
                "slo_attainment": n_good / n_requests if n_requests else np.nan,
                "goodput_rps": n_good / run_duration if run_duration > 0 else np.nan,
                "cache_hit_rate": cache_hit_rate,
                "ttft_p50": _quantile(ttft, 0.50),
                "ttft_p95": _quantile(ttft, 0.95),
                "ttft_p99": _quantile(ttft, 0.99),
                "tpot_p50": _quantile(tpot, 0.50),
                "tpot_p95": _quantile(tpot, 0.95),
                "error_rate": float((~status_ok).mean()) if n_requests else np.nan,
            }
        )
    return pd.DataFrame(result, columns=(*RUN_KEYS, "duration", *RUN_METRICS))


def across_repeats(per_run_df: pd.DataFrame) -> pd.DataFrame:
    """Return means, sample standard deviations and 95% CI half-widths per grid cell."""
    columns = [*GROUP_KEYS, "n_repeats"]
    for metric in RUN_METRICS:
        columns.extend((f"{metric}_mean", f"{metric}_std", f"{metric}_ci"))
    if per_run_df.empty:
        return pd.DataFrame(columns=columns)

    rows = []
    for key, group in per_run_df.groupby(list(GROUP_KEYS), sort=True, dropna=False):
        row = dict(zip(GROUP_KEYS, key, strict=True))
        row["n_repeats"] = int(group["repeat"].nunique())
        for metric in RUN_METRICS:
            values = (
                pd.to_numeric(group[metric], errors="coerce").dropna()
                if metric in group
                else pd.Series(dtype=float)
            )
            if values.empty:
                mean = std = ci = np.nan
            elif len(values) == 1:
                mean, std, ci = float(values.iloc[0]), 0.0, 0.0
            else:
                mean = float(values.mean())
                std = float(values.std(ddof=1))
                ci = 1.96 * std / math.sqrt(len(values))
            row[f"{metric}_mean"] = mean
            row[f"{metric}_std"] = std
            row[f"{metric}_ci"] = ci
        rows.append(row)
    return pd.DataFrame(rows, columns=columns)


def replica_load(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize request counts and token work by run, domain, and replica."""
    columns = (
        "run",
        "policy",
        "mix",
        "rate",
        "repeat",
        "domain",
        "replica",
        "request_count",
        "work_tokens",
        "work_imbalance",
    )
    frame = _measure(df)
    if frame.empty:
        return pd.DataFrame(columns=columns)

    output = []
    for _, requests in frame.groupby("run", sort=True, dropna=False):
        metadata = {key: requests[key].iloc[0] for key in RUN_KEYS if key in requests}
        domains = ["all", "finance", "coding"]
        domains.extend(
            sorted(set(requests["domain"].dropna()) - {"finance", "coding"})
        )
        for domain in domains:
            subset = requests if domain == "all" else requests.loc[requests["domain"].eq(domain)]
            replica_stats = {}
            for replica in (0, 1):
                assigned = subset.loc[pd.to_numeric(subset["replica"], errors="coerce").eq(replica)]
                prompt = pd.to_numeric(assigned["prompt_tokens"], errors="coerce").fillna(0)
                output_tokens = pd.to_numeric(assigned["output_tokens"], errors="coerce").fillna(0)
                replica_stats[replica] = {
                    "request_count": int(len(assigned)),
                    "work_tokens": float((prompt + output_tokens).sum()),
                }
            work0 = replica_stats[0]["work_tokens"]
            work1 = replica_stats[1]["work_tokens"]
            imbalance = abs(work0 - work1) / (work0 + work1) if work0 + work1 else np.nan
            for replica in (0, 1):
                output.append(
                    {
                        **metadata,
                        "domain": domain,
                        "replica": replica,
                        **replica_stats[replica],
                        "work_imbalance": imbalance,
                    }
                )
    return pd.DataFrame(output, columns=columns)


def metric_load(metrics_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize running and waiting requests per run and replica."""
    keys = ("run", "policy", "mix", "rate", "repeat", "replica")
    columns = (*keys, "running_mean", "running_max", "waiting_mean")
    if metrics_df.empty:
        return pd.DataFrame(columns=columns)

    frame = metrics_df.copy()
    for column in ("running", "waiting"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    grouped = frame.groupby(list(keys), sort=True, dropna=False)
    return (
        grouped.agg(
            running_mean=("running", "mean"),
            running_max=("running", "max"),
            waiting_mean=("waiting", "mean"),
        )
        .reset_index()
        .reindex(columns=columns)
    )


def crossover(across_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare affinity with static and return per-cell deltas and crossover rates."""
    delta_columns = (
        "mix",
        "rate",
        "delta_attainment",
        "delta_attainment_ci",
        "significant",
        "delta_goodput",
        "delta_goodput_ci",
        "significant_goodput",
    )
    threshold_columns = ("mix", "lowest_rate_affinity_beats_static")
    deltas = []
    thresholds = []

    mixes = sorted(across_df["mix"].dropna().unique()) if not across_df.empty else []
    for mix in mixes:
        mix_rows = across_df.loc[across_df["mix"].eq(mix)]
        rates = sorted(mix_rows["rate"].dropna().unique())
        winning_rates = []
        for rate in rates:
            cell = mix_rows.loc[mix_rows["rate"].eq(rate)].set_index("policy")
            affinity = cell.loc["affinity"] if "affinity" in cell.index else None
            static = cell.loc["static"] if "static" in cell.index else None
            if affinity is not None and static is not None:
                delta_attainment = (
                    affinity["slo_attainment_mean"] - static["slo_attainment_mean"]
                )
                attainment_ci = math.sqrt(
                    affinity["slo_attainment_ci"] ** 2 + static["slo_attainment_ci"] ** 2
                )
                delta_goodput = affinity["goodput_rps_mean"] - static["goodput_rps_mean"]
                goodput_ci = math.sqrt(
                    affinity["goodput_rps_ci"] ** 2 + static["goodput_rps_ci"] ** 2
                )
            else:
                delta_attainment = attainment_ci = np.nan
                delta_goodput = goodput_ci = np.nan
            deltas.append(
                {
                    "mix": mix,
                    "rate": rate,
                    "delta_attainment": delta_attainment,
                    "delta_attainment_ci": attainment_ci,
                    "significant": bool(
                        pd.notna(delta_attainment)
                        and pd.notna(attainment_ci)
                        and abs(delta_attainment) > attainment_ci
                    ),
                    "delta_goodput": delta_goodput,
                    "delta_goodput_ci": goodput_ci,
                    "significant_goodput": bool(
                        pd.notna(delta_goodput)
                        and pd.notna(goodput_ci)
                        and abs(delta_goodput) > goodput_ci
                    ),
                }
            )
            if pd.notna(delta_attainment) and delta_attainment > 0:
                winning_rates.append(rate)
        thresholds.append(
            {
                "mix": mix,
                "lowest_rate_affinity_beats_static": (
                    min(winning_rates) if winning_rates else None
                ),
            }
        )

    threshold_frame = pd.DataFrame(thresholds, columns=threshold_columns)
    if not threshold_frame.empty:
        threshold_frame["lowest_rate_affinity_beats_static"] = pd.Series(
            [row["lowest_rate_affinity_beats_static"] for row in thresholds],
            dtype=object,
        )
    return pd.DataFrame(deltas, columns=delta_columns), threshold_frame
