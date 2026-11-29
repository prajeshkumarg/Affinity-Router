"""Smoke test for running vLLM replicas.

For each replica port, checks that:
  1. /v1/models lists the base model and both adapters (base, finance, coding)
  2. each of the three answers a chat request
  3. streaming works, and reports time to first token (TTFT)
  4. the prefix cache gets hits when the same long prefix is sent twice
It also records every `vllm:` metric name the server exposes, for the metrics scraper.

Usage:
    python -m bench.smoke_vllm --ports 8000,8001 --out logs/smoke.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time

import httpx

PROMPTS = {
    "base": "In one sentence, what is a limit order?",
    "finance": (
        "What is the sentiment of this news? Please choose an answer from "
        "{negative/neutral/positive}.\n\nShares of Acme Corp jumped 12% after record earnings."
    ),
    "coding": "Write a Python function that returns the n-th Fibonacci number iteratively.",
}

# ~1.5k tokens of shared context, like the start of a finance session.
LONG_PREFIX = "Quarterly report excerpt. " + " ".join(
    f"Line {i}: revenue in segment {i % 7} grew {i % 13} percent." for i in range(150)
)

METRIC_LINE = re.compile(r"^(vllm:[a-zA-Z0-9_:]+)(\{[^}]*\})?\s+([-+0-9.eE]+|NaN)$")


def parse_metrics(text: str) -> dict[str, float]:
    """Sum each vllm: metric over its label sets."""
    out: dict[str, float] = {}
    for line in text.splitlines():
        m = METRIC_LINE.match(line.strip())
        if m and m.group(3) != "NaN":
            out[m.group(1)] = out.get(m.group(1), 0.0) + float(m.group(3))
    return out


def find_metric(metrics: dict[str, float], *needles: str) -> str | None:
    # Prefer core vllm: metrics over variants like vllm:external_prefix_cache_* (always 0 here).
    for name in sorted(metrics, key=lambda n: ("external" in n, n)):
        if all(n in name for n in needles) and not name.endswith(("_created", "_bucket")):
            return name
    return None


def chat(client: httpx.Client, model: str, content: str, max_tokens: int = 96) -> dict:
    t0 = time.perf_counter()
    r = client.post(
        "/v1/chat/completions",
        json={
            "model": model,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": max_tokens,
            "temperature": 0,
        },
    )
    r.raise_for_status()
    body = r.json()
    return {
        "latency_s": round(time.perf_counter() - t0, 3),
        "text": body["choices"][0]["message"]["content"],
        "usage": body.get("usage"),
    }


def stream_ttft(client: httpx.Client, model: str, content: str) -> dict:
    t0 = time.perf_counter()
    ttft, chunks = None, 0
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": 64,
        "temperature": 0,
        "stream": True,
    }
    with client.stream("POST", "/v1/chat/completions", json=payload) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            delta = json.loads(line[6:])["choices"][0].get("delta", {})
            if delta.get("content"):
                chunks += 1
                if ttft is None:
                    ttft = time.perf_counter() - t0
    return {
        "ttft_s": round(ttft or -1, 4),
        "e2e_s": round(time.perf_counter() - t0, 3),
        "content_chunks": chunks,
    }


def check_port(port: int) -> dict:
    result: dict = {"port": port, "checks": {}}
    with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=300) as c:
        models = [m["id"] for m in c.get("/v1/models").json()["data"]]
        result["models"] = models
        result["checks"]["models_listed"] = all(m in models for m in ("base", "finance", "coding"))

        result["responses"] = {m: chat(c, m, p) for m, p in PROMPTS.items()}
        result["checks"]["all_models_answer"] = all(
            r["text"].strip() for r in result["responses"].values()
        )

        result["streaming"] = stream_ttft(c, "finance", PROMPTS["finance"])
        result["checks"]["streaming_ok"] = result["streaming"]["content_chunks"] > 0

        before = parse_metrics(c.get("/metrics").text)
        question = LONG_PREFIX + "\n\nWhich segment grew fastest? Answer briefly."
        first = chat(c, "finance", question, max_tokens=16)
        second = chat(c, "finance", question, max_tokens=16)
        after = parse_metrics(c.get("/metrics").text)

        hits = find_metric(after, "prefix_cache", "hit")
        queries = find_metric(after, "prefix_cache", "quer")
        delta_hits = after.get(hits, 0) - before.get(hits, 0) if hits else None
        delta_queries = after.get(queries, 0) - before.get(queries, 0) if queries else None
        result["prefix_cache"] = {
            "hits_metric": hits,
            "queries_metric": queries,
            "delta_hits_tokens": delta_hits,
            "delta_queries_tokens": delta_queries,
            "first_latency_s": first["latency_s"],
            "second_latency_s": second["latency_s"],
            "prompt_tokens": (first.get("usage") or {}).get("prompt_tokens"),
        }
        result["checks"]["prefix_cache_hits"] = bool(delta_hits and delta_hits > 0)

        result["metric_names"] = sorted(after)
        result["queue_metrics"] = {
            "running": find_metric(after, "num_requests_running"),
            "waiting": find_metric(after, "num_requests_waiting"),
            "kv_usage": find_metric(after, "cache_usage") or find_metric(after, "kv_cache"),
        }
    result["passed"] = all(result["checks"].values())
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ports", default="8000")
    parser.add_argument("--out", default="logs/smoke.json")
    args = parser.parse_args()

    results = [check_port(int(p)) for p in args.ports.split(",")]
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)

    for r in results:
        print(f"\n=== port {r['port']}: {'PASS' if r['passed'] else 'FAIL'} ===")
        for name, ok in r["checks"].items():
            print(f"  {'ok  ' if ok else 'FAIL'} {name}")
        for model, resp in r["responses"].items():
            print(f"  [{model}] {resp['latency_s']}s: {resp['text'][:120]!r}")
        print(f"  streaming: {r['streaming']}")
        print(f"  prefix cache: {r['prefix_cache']}")
        print(f"  queue metrics: {r['queue_metrics']}")
    print(f"\nfull results: {args.out}")
    sys.exit(0 if all(r["passed"] for r in results) else 1)


if __name__ == "__main__":
    main()
