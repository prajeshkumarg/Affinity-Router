"""Command-line entry point for Phase 6 analysis."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd

from analysis.aggregate import across_repeats, crossover, metric_load, per_run, replica_load
from analysis.load import load_metrics, load_runs
from analysis.plots import MIXES, POLICIES, plot_results


def _format(value, ci) -> str:
    if pd.isna(value):
        return "—"
    return f"{value:.3f} ± {ci:.3f}" if pd.notna(ci) else f"{value:.3f} ± n/a"


def _coverage_table(per_run_df: pd.DataFrame) -> pd.DataFrame:
    columns = ("policy", "mix", "rate", "n_runs")
    if per_run_df.empty:
        return pd.DataFrame(columns=columns)
    rates = sorted(pd.to_numeric(per_run_df["rate"], errors="coerce").dropna().unique())
    mixes = list(dict.fromkeys((*MIXES, *sorted(per_run_df["mix"].dropna().unique()))))
    policies = list(
        dict.fromkeys((*POLICIES, *sorted(per_run_df["policy"].dropna().unique())))
    )
    observed = (
        per_run_df.groupby(["policy", "mix", "rate"], sort=True)["run"]
        .nunique()
        .to_dict()
    )
    return pd.DataFrame(
        [
            {"policy": policy, "mix": mix, "rate": rate,
             "n_runs": int(observed.get((policy, mix, rate), 0))}
            for policy in policies
            for mix in mixes
            for rate in rates
        ],
        columns=columns,
    )


def _summary_markdown(counts: pd.DataFrame, across_df: pd.DataFrame) -> str:
    lines = [
        "## Repeat coverage",
        "",
        "| Policy | Mix | Rate | Runs | Status |",
        "|---|---|---:|---:|---|",
    ]
    if counts.empty:
        lines.append("| — | — | — | 0 | no runs loaded |")
    else:
        for row in counts.itertuples(index=False):
            status = "OK" if row.n_runs >= 3 else "FEWER THAN 3 REPEATS"
            lines.append(
                f"| {row.policy} | {row.mix} | {row.rate:g} | "
                f"{row.n_runs} | {status} |"
            )

    lines.extend(
        (
            "",
            "## SLO attainment (mean ± 95% CI)",
            "",
            "| Policy | Mix | Rate | Attainment |",
            "|---|---|---:|---:|",
        )
    )
    if across_df.empty:
        lines.append("| — | — | — | no data |")
    else:
        ordered = across_df.sort_values(["policy", "mix", "rate"])
        for row in ordered.itertuples(index=False):
            lines.append(
                f"| {row.policy} | {row.mix} | {row.rate:g} | "
                f"{_format(row.slo_attainment_mean, row.slo_attainment_ci)} |"
            )
    return "\n".join(lines) + "\n"


def _print_coverage(counts: pd.DataFrame) -> None:
    print("Runs found per (policy, mix, rate):")
    if counts.empty:
        print("  no complete measure-phase runs found")
        return
    for row in counts.itertuples(index=False):
        note = " (fewer than 3 repeats)" if row.n_runs < 3 else ""
        print(f"  {row.policy}, {row.mix}, {row.rate:g}: {row.n_runs}{note}")


def run_analysis(args) -> None:
    root = Path(args.root)
    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)

    requests = load_runs(root, kind=args.kind)
    metrics = load_metrics(root)
    run_table = per_run(requests, args.slo_ttft, args.slo_tpot, duration=None)
    across = across_repeats(run_table)
    replicas = replica_load(requests)
    metric_table = metric_load(metrics)
    crossover_table, crossover_thresholds = crossover(across)

    tables = {
        "per_run.csv": run_table,
        "across_repeats.csv": across,
        "replica_load.csv": replicas,
        "metric_load.csv": metric_table,
        "crossover.csv": crossover_table,
        "crossover_thresholds.csv": crossover_thresholds,
    }
    for filename, table in tables.items():
        table.to_csv(output / filename, index=False)
    counts = _coverage_table(run_table)
    counts.to_csv(output / "run_counts.csv", index=False)
    plot_results(across, crossover_table, replicas, metric_table, output, args.slo_ttft)

    _print_coverage(counts)
    summary = _summary_markdown(counts, across)
    print(summary, end="")
    (output / "results.md").write_text(summary)


def parse_args(argv=None):
    default_data = Path(os.environ.get("AR_DATA", "artifacts"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=default_data / "runs")
    parser.add_argument("--out", type=Path, default=default_data / "analysis")
    parser.add_argument("--slo-ttft", type=float, default=0.30)
    parser.add_argument("--slo-tpot", type=float, default=0.0471)
    parser.add_argument("--kind", choices=("grid", "pilot"), default="grid")
    return parser.parse_args(argv)


def main(argv=None) -> None:
    run_analysis(parse_args(argv))


if __name__ == "__main__":
    main()
