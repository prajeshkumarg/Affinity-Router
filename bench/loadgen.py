"""Load generator: replay a session trace against the router (or one vLLM) and time every request.

Traffic model
  * Sessions start as a Poisson process at --rate sessions/s, taken from the trace in order
    (starting at --session-offset).
  * Each session sends its turns one after another: send, wait for the full streamed reply,
    pause for an exponential think time (mean --think-mean s), send the next turn.
    history="replace" turns are sent alone; history="append" turns accumulate the conversation,
    including the real replies (see workload/build_traces.py).
  * Arrivals are open-loop: new sessions keep arriving when the server is backed up.

Timeline: [warmup][measure (--duration)][drain]. Each request is tagged with the phase its send
time falls in. After the measure window no new requests are sent; in-flight ones get up to
--drain seconds, then are recorded as "timeout".

Every request carries headers X-Session-Id and X-Domain, and model = the session's adapter.

Output: one run folder (format in docs/run-format.md):
    config.json  requests.jsonl  metrics.jsonl  summary.json

Usage:
    python -m bench.loadgen --trace artifacts/traces/mix_70_30.jsonl --url http://127.0.0.1:9000 \
        --rate 0.5 --metrics-urls http://127.0.0.1:8000,http://127.0.0.1:8001 \
        --out runs/affinity_70_30_r0.5_rep0 --label policy=affinity --label mix=70_30
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import subprocess
import time
from pathlib import Path

import httpx

from bench.metrics import tracked
from bench.summary import summarize


class Run:
    def __init__(self, args):
        self.args = args
        self.t0 = 0.0
        self.measure_start = args.warmup
        self.measure_end = args.warmup + args.duration
        self.out = Path(args.out)
        self.req_file = None
        self.inflight = 0
        # Arrivals use their own RNG and each session gets its own think-time RNG, so every
        # policy sees identical offered traffic regardless of how fast responses come back.
        self.arrival_rng = random.Random(f"{args.seed}-arrivals")

    def now(self) -> float:
        return time.perf_counter() - self.t0

    def phase(self, t: float) -> str:
        if t < self.measure_start:
            return "warmup"
        return "measure" if t < self.measure_end else "drain"

    def record(self, rec: dict) -> None:
        self.req_file.write(json.dumps(rec) + "\n")
        self.req_file.flush()


async def send_turn(
    run: Run,
    client: httpx.AsyncClient,
    session: dict,
    turn: int,
    messages: list[dict],
    max_tokens: int,
) -> tuple[dict, str]:
    t_send = run.now()
    rec = {
        "session_id": session["session_id"],
        "domain": session["domain"],
        "model": session["model"],
        "turn": turn,
        "phase": run.phase(t_send),
        "t_send": round(t_send, 4),
        "t_first": None,
        "t_done": None,
        "ttft_s": None,
        "tpot_s": None,
        "e2e_s": None,
        "prompt_tokens": None,
        "output_tokens": None,
        "cached_tokens": None,
        "replica": None,
        "status": "error",
        "error": None,
    }
    payload = {
        "model": session["model"],
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    headers = {"X-Session-Id": session["session_id"], "X-Domain": session["domain"]}
    parts: list[str] = []
    chunks = 0
    run.inflight += 1
    try:
        async with client.stream(
            "POST", "/v1/chat/completions", json=payload, headers=headers
        ) as r:
            rec["replica"] = r.headers.get("x-replica")
            if r.status_code != 200:
                rec["error"] = f"http {r.status_code}: {(await r.aread())[:200]!r}"
                return rec, ""
            async for line in r.aiter_lines():
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                msg = json.loads(line[6:])
                if msg.get("usage"):
                    u = msg["usage"]
                    rec["prompt_tokens"] = u.get("prompt_tokens")
                    rec["output_tokens"] = u.get("completion_tokens")
                    details = u.get("prompt_tokens_details") or {}
                    rec["cached_tokens"] = details.get("cached_tokens")
                for ch in msg.get("choices") or []:
                    text = (ch.get("delta") or {}).get("content")
                    if text:
                        if rec["t_first"] is None:
                            rec["t_first"] = round(run.now(), 4)
                        parts.append(text)
                        chunks += 1
        rec["t_done"] = round(run.now(), 4)
        rec["status"] = "ok"
    except asyncio.CancelledError:
        rec["status"] = "timeout"
        rec["error"] = "cancelled at end of drain"
        raise
    except (httpx.HTTPError, json.JSONDecodeError) as e:
        rec["error"] = f"{type(e).__name__}: {e}"[:300]
    finally:
        run.inflight -= 1
        if rec["status"] == "ok":
            rec["e2e_s"] = round(rec["t_done"] - t_send, 4)
            if rec["t_first"] is not None:
                rec["ttft_s"] = round(rec["t_first"] - t_send, 4)
                n = rec["output_tokens"] or chunks
                if n and n > 1:
                    rec["tpot_s"] = round((rec["t_done"] - rec["t_first"]) / (n - 1), 5)
            else:
                rec["status"] = "error"
                rec["error"] = "no content tokens"
        run.record(rec)
    return rec, "".join(parts)


async def run_session(run: Run, client: httpx.AsyncClient, session: dict) -> None:
    history: list[dict] = []
    think_rng = random.Random(f"{run.args.seed}-{session['session_id']}")
    for k, turn in enumerate(session["turns"]):
        if run.now() >= run.measure_end:
            return
        if session["history"] == "append":
            messages = history + [{"role": "user", "content": turn["user"]}]
        else:
            messages = [{"role": "user", "content": turn["user"]}]
        rec, reply = await send_turn(run, client, session, k, messages, turn["max_tokens"])
        if rec["status"] != "ok":
            return
        if session["history"] == "append":
            history = messages + [{"role": "assistant", "content": reply}]
        await asyncio.sleep(think_rng.expovariate(1 / run.args.think_mean))


async def scrape_metrics(run: Run, urls: list[str], stop: asyncio.Event) -> None:
    f = (run.out / "metrics.jsonl").open("w")
    async with httpx.AsyncClient(timeout=5) as c:
        while not stop.is_set():
            t = round(run.now(), 3)
            for i, u in enumerate(urls):
                try:
                    vals = tracked((await c.get(f"{u}/metrics")).text)
                except httpx.HTTPError:
                    vals = None
                f.write(json.dumps({"t": t, "replica": i, "url": u, "values": vals}) + "\n")
            f.flush()
            try:
                await asyncio.wait_for(stop.wait(), timeout=run.args.scrape_interval)
            except TimeoutError:
                pass
    f.close()


async def wait_idle(c: httpx.AsyncClient, url: str, timeout: float) -> bool:
    """Wait until a replica reports no running or waiting requests (from its /metrics)."""
    deadline = time.monotonic() + timeout
    while True:
        try:
            vals = tracked((await c.get(f"{url}/metrics")).text)
            if not (vals.get("running") or 0) and not (vals.get("waiting") or 0):
                return True
        except httpx.HTTPError:
            pass
        if time.monotonic() >= deadline:
            return False
        await asyncio.sleep(1)


async def reset_caches(
    urls: list[str], idle_timeout: float = 120, attempts: int = 5
) -> dict[str, bool]:
    """Empty each replica's prefix cache before a run.

    vLLM exposes POST /reset_prefix_cache when VLLM_SERVER_DEV_MODE=1. It can only free cache
    blocks that no request is using, and requests aborted at the end of the previous run take a
    moment to clear. So: wait until the replica is idle, then reset, retrying a few times.
    """
    out = {}
    async with httpx.AsyncClient(timeout=30) as c:
        for u in urls:
            out[u] = False
            idle = await wait_idle(c, u, idle_timeout)
            for _ in range(attempts):
                try:
                    if idle and (await c.post(f"{u}/reset_prefix_cache")).status_code == 200:
                        out[u] = True
                        break
                except httpx.HTTPError:
                    pass
                await asyncio.sleep(2)
                idle = await wait_idle(c, u, idle_timeout)
            if not out[u]:
                print(
                    f"WARNING: prefix cache reset failed on {u} after {attempts} attempts",
                    flush=True,
                )
    return out


def load_trace(path: str, offset: int) -> list[dict]:
    with open(path) as f:
        sessions = [json.loads(line) for line in f]
    return sessions[offset:]


def git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return None


async def main_async(args) -> None:
    run = Run(args)
    run.out.mkdir(parents=True, exist_ok=True)
    sessions = load_trace(args.trace, args.session_offset)
    metrics_urls = [u for u in (args.metrics_urls or "").split(",") if u]
    reset_urls = [u for u in (args.reset_urls or "").split(",") if u]
    cache_reset = await reset_caches(reset_urls) if reset_urls else {}
    failed_resets = [url for url, reset in cache_reset.items() if not reset]
    if failed_resets:
        raise RuntimeError(f"Failed to reset prefix cache on: {', '.join(failed_resets)}")

    labels = dict(kv.split("=", 1) for kv in args.label)
    config = {
        **{k: v for k, v in vars(args).items() if k != "label"},
        "duration_s": args.duration,
        "labels": labels,
        "trace_sessions_available": len(sessions),
        "cache_reset": cache_reset,
        "git_commit": git_commit(),
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "host": os.uname().nodename,
    }
    (run.out / "config.json").write_text(json.dumps(config, indent=2))

    limits = httpx.Limits(max_connections=None, max_keepalive_connections=512)
    timeout = httpx.Timeout(args.request_timeout, connect=10)
    stop = asyncio.Event()
    run.req_file = (run.out / "requests.jsonl").open("w")
    run.t0 = time.perf_counter()
    scraper = asyncio.create_task(scrape_metrics(run, metrics_urls, stop)) if metrics_urls else None

    tasks: list[asyncio.Task] = []
    started = 0
    async with httpx.AsyncClient(base_url=args.url, limits=limits, timeout=timeout) as client:
        next_arrival = run.arrival_rng.expovariate(args.rate)
        while next_arrival < run.measure_end:
            delay = next_arrival - run.now()
            if delay > 0:
                await asyncio.sleep(delay)
            if started >= len(sessions):
                print(f"WARNING: trace exhausted after {started} sessions", flush=True)
                break
            tasks.append(asyncio.create_task(run_session(run, client, sessions[started])))
            started += 1
            next_arrival += run.arrival_rng.expovariate(args.rate)
            if started % 50 == 0:
                print(f"t={run.now():6.1f}s sessions={started} inflight={run.inflight}", flush=True)

        remaining = run.measure_end - run.now()
        if remaining > 0:
            await asyncio.sleep(remaining)
        _, pending = await asyncio.wait(tasks, timeout=args.drain) if tasks else (set(), set())
        for t in pending:
            t.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

    stop.set()
    if scraper:
        await scraper
    run.req_file.close()

    summary = summarize(run.out, args.slo_ttft, args.slo_tpot)
    summary["sessions_started"] = started
    summary["timed_out_in_drain"] = len(pending)
    (run.out / "summary.json").write_text(json.dumps(summary, indent=2))
    a = summary["all"]
    print(
        f"done: {started} sessions, {a['requests']} measured requests "
        f"({summary['achieved_request_rate']} req/s), ok={a['ok']} errors={a['errors']}, "
        f"TTFT p50/p95={a['ttft_p50']}/{a['ttft_p95']}s, TPOT p50={a['tpot_p50']}s, "
        f"cache hit={a['cache_hit_rate']}"
        + (f", goodput={summary['goodput_rps']} req/s" if "goodput_rps" in summary else ""),
        flush=True,
    )


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--trace", required=True)
    p.add_argument("--url", required=True, help="router or vLLM base URL")
    p.add_argument("--rate", type=float, required=True, help="session arrivals per second")
    p.add_argument("--out", required=True, help="run folder to create")
    p.add_argument("--warmup", type=float, default=30)
    p.add_argument("--duration", type=float, default=240, help="measurement window (s)")
    p.add_argument("--drain", type=float, default=60)
    p.add_argument("--think-mean", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--session-offset", type=int, default=0, help="skip this many sessions")
    p.add_argument("--request-timeout", type=float, default=180)
    p.add_argument("--metrics-urls", default="", help="comma-separated vLLM base URLs to scrape")
    p.add_argument("--reset-urls", default="", help="vLLM base URLs whose prefix cache to reset")
    p.add_argument("--scrape-interval", type=float, default=2.0)
    p.add_argument("--slo-ttft", type=float, default=None)
    p.add_argument("--slo-tpot", type=float, default=None)
    p.add_argument("--label", action="append", default=[], help="key=value, stored in config")
    return p.parse_args(argv)


def main(argv=None) -> None:
    asyncio.run(main_async(parse_args(argv)))


if __name__ == "__main__":
    main()
