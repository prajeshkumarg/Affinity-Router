"""Scrape vLLM's Prometheus /metrics endpoint into a few named numbers."""

from __future__ import annotations

import re

METRIC_LINE = re.compile(r"^(vllm:[a-zA-Z0-9_:]+)(\{[^}]*\})?\s+([-+0-9.eE]+|NaN)$")

# Metric names confirmed on vLLM 0.34 by the smoke test (logs/smoke-*.json).
TRACKED = {
    "running": "vllm:num_requests_running",
    "waiting": "vllm:num_requests_waiting",
    "kv_cache_usage": "vllm:kv_cache_usage_perc",
    "prefix_cache_hits": "vllm:prefix_cache_hits_total",
    "prefix_cache_queries": "vllm:prefix_cache_queries_total",
    "prompt_tokens": "vllm:prompt_tokens_total",
    "generation_tokens": "vllm:generation_tokens_total",
    "preemptions": "vllm:num_preemptions_total",
}


def parse_metrics(text: str) -> dict[str, float]:
    """Every vllm: metric, summed over its label sets."""
    out: dict[str, float] = {}
    for line in text.splitlines():
        m = METRIC_LINE.match(line.strip())
        if m and m.group(3) != "NaN":
            out[m.group(1)] = out.get(m.group(1), 0.0) + float(m.group(3))
    return out


def tracked(text: str) -> dict[str, float | None]:
    allm = parse_metrics(text)
    return {short: allm.get(full) for short, full in TRACKED.items()}
