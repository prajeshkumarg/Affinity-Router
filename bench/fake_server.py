"""A fake vLLM server for testing the load generator, router and grid driver without a GPU.

Speaks the parts of vLLM's OpenAI-compatible API the project uses:
  GET  /health, /v1/models, /metrics
  POST /v1/chat/completions  (streaming and non-streaming, usage with cached_tokens)
  POST /reset_prefix_cache

Timing model (rough, but load-dependent, so overload looks like overload):
  TTFT = base + prefill_per_token * uncached_prompt_tokens, scaled by concurrency
  TPOT = decode_per_token * (1 + running / batch_knee)
Prefix cache: remembers the last prompt seen per session (LRU, bounded), so a later turn whose
prompt starts with an earlier one gets the shared part as cached tokens. Tokens ~= chars / 4.

Usage:
    python -m bench.fake_server --port 8000 [--name replica0]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import time
from collections import OrderedDict

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse

MODELS = ["base", "finance", "coding"]


class Sim:
    def __init__(self, args):
        self.args = args
        self.running = 0
        self.waiting = 0
        self.hits = 0
        self.queries = 0
        self.prompt_total = 0
        self.gen_total = 0
        self.cache: OrderedDict[str, str] = OrderedDict()
        self.slots = asyncio.Semaphore(args.max_running)
        self.rng = random.Random(args.seed)

    def lookup(self, key: str, prompt: str) -> int:
        prev = self.cache.get(key, "")
        shared = len(os.path.commonprefix([prev, prompt]))
        self.cache[key] = prompt
        self.cache.move_to_end(key)
        while len(self.cache) > self.args.cache_sessions:
            self.cache.popitem(last=False)
        return shared // 4

    def reset(self):
        self.cache.clear()


def build_app(args) -> FastAPI:
    app = FastAPI()
    sim = Sim(args)

    @app.get("/health")
    async def health():
        return PlainTextResponse("")

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": m, "object": "model"} for m in MODELS]}

    @app.post("/reset_prefix_cache")
    async def reset():
        sim.reset()
        return PlainTextResponse("")

    @app.get("/metrics")
    async def metrics():
        lab = f'{{engine="0",model_name="base",replica="{args.name}"}}'
        usage = min(1.0, len(sim.cache) / args.cache_sessions)
        lines = [
            f"vllm:num_requests_running{lab} {sim.running}",
            f"vllm:num_requests_waiting{lab} {sim.waiting}",
            f"vllm:kv_cache_usage_perc{lab} {usage}",
            f"vllm:prefix_cache_hits_total{lab} {float(sim.hits)}",
            f"vllm:prefix_cache_queries_total{lab} {float(sim.queries)}",
            f"vllm:prompt_tokens_total{lab} {float(sim.prompt_total)}",
            f"vllm:generation_tokens_total{lab} {float(sim.gen_total)}",
            f"vllm:num_preemptions_total{lab} 0.0",
        ]
        return PlainTextResponse("\n".join(lines) + "\n")

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        body = await request.json()
        model = body.get("model", "base")
        if model not in MODELS:
            return JSONResponse({"error": {"message": f"unknown model {model}"}}, status_code=404)
        prompt = json.dumps(body["messages"])
        prompt_tokens = max(1, len(prompt) // 4)
        key = request.headers.get("x-session-id") or prompt[:200]
        cached = min(sim.lookup(key, prompt), prompt_tokens - 1)
        max_tokens = int(body.get("max_tokens") or 64)
        n_out = max(1, int(max_tokens * sim.rng.uniform(0.5, 1.0)))
        stream = bool(body.get("stream"))
        want_usage = bool((body.get("stream_options") or {}).get("include_usage"))

        sim.waiting += 1
        await sim.slots.acquire()
        sim.waiting -= 1
        sim.running += 1
        sim.queries += prompt_tokens
        sim.hits += cached
        sim.prompt_total += prompt_tokens
        load = 1 + sim.running / args.batch_knee
        ttft = (args.ttft_base + args.prefill_per_token * (prompt_tokens - cached)) * load
        tpot = args.decode_per_token * load
        usage = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": n_out,
            "total_tokens": prompt_tokens + n_out,
            "prompt_tokens_details": {"cached_tokens": cached},
        }
        rid = f"chatcmpl-{time.time_ns()}"

        def release():
            sim.running -= 1
            sim.gen_total += n_out
            sim.slots.release()

        headers = {"x-replica": args.name}
        if not stream:
            await asyncio.sleep(ttft + tpot * (n_out - 1))
            release()
            text = " ".join(["tok"] * n_out)
            return JSONResponse(
                {
                    "id": rid,
                    "object": "chat.completion",
                    "model": model,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": text},
                            "finish_reason": "length",
                        }
                    ],
                    "usage": usage,
                },
                headers=headers,
            )

        async def gen():
            try:
                await asyncio.sleep(ttft)
                for i in range(n_out):
                    if i:
                        await asyncio.sleep(tpot)
                    chunk = {
                        "id": rid,
                        "object": "chat.completion.chunk",
                        "model": model,
                        "choices": [
                            {"index": 0, "delta": {"content": "tok "}, "finish_reason": None}
                        ],
                    }
                    yield f"data: {json.dumps(chunk)}\n\n"
                end = {
                    "id": rid,
                    "object": "chat.completion.chunk",
                    "model": model,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}],
                }
                yield f"data: {json.dumps(end)}\n\n"
                if want_usage:
                    yield f"data: {json.dumps({'id': rid, 'choices': [], 'usage': usage})}\n\n"
                yield "data: [DONE]\n\n"
            finally:
                release()

        return StreamingResponse(gen(), media_type="text/event-stream", headers=headers)

    return app


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--name", default=None, help="replica name returned in x-replica")
    p.add_argument("--ttft-base", type=float, default=0.03)
    p.add_argument("--prefill-per-token", type=float, default=0.00008)
    p.add_argument("--decode-per-token", type=float, default=0.012)
    p.add_argument("--batch-knee", type=float, default=32)
    p.add_argument("--max-running", type=int, default=64)
    p.add_argument("--cache-sessions", type=int, default=80)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    args.name = args.name or f"fake-{args.port}"
    uvicorn.run(build_app(args), host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
