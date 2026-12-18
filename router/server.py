"""Affinity Router HTTP server.

Sits between clients (bench.loadgen) and the vLLM replicas. For each request it reads
X-Session-Id and X-Domain (falls back to the body's "model" as the domain), asks the policy for a
replica, forwards the request unchanged and streams the response back byte for byte.

Endpoints
  POST /v1/chat/completions, /v1/completions   routed + streamed
  GET  /v1/models, /health                       proxied to replica 0 / answered locally
  GET  /router/state                             policy, theta, in-flight per replica, #sessions
  POST /router/reset                             JSON body, all optional: policy, theta,
                                                 events_log, reset_caches. Clears the session
                                                 map; optionally switches
                                                 policy, starts a new event log, and resets
                                                 every replica's prefix cache
  GET  /router/events                            live Server-Sent Events of routing decisions
  GET  /router/sessions?limit=N                  the router's session table (most recent first):
                                                 chat -> GPU, turns, moves, last decision reason

Response headers added: x-replica (replica index), x-route-reason (decision reason).

Event log (JSONL, one line per routed request):
  {"t": unix_s, "session_id", "domain", "replica", "reason", "policy", "inflight": [..]}

Usage:
    python -m router.server --backends http://127.0.0.1:8000,http://127.0.0.1:8001 \
        --policy affinity --theta 4 --port 9000 --events-log runs/x/router_events.jsonl
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from collections import OrderedDict, deque
from pathlib import Path

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse

from router.policies import POLICIES, RouterState

HOP_HEADERS = {"host", "content-length", "connection", "transfer-encoding", "accept-encoding"}


class Router:
    def __init__(self, backends: list[str], policy: str, theta: int, events_log: str | None):
        self.backends = backends
        self.state = RouterState(n_replicas=len(backends), policy=policy, theta=theta)
        self.client = httpx.AsyncClient(
            timeout=httpx.Timeout(None, connect=10),
            limits=httpx.Limits(max_connections=None, max_keepalive_connections=1024),
        )
        self.recent: deque[dict] = deque(maxlen=2000)
        # Read-only view of the session table for the dashboard (bounded, most recent last).
        self.sessions_info: OrderedDict[str, dict] = OrderedDict()
        self.listeners: set[asyncio.Queue] = set()
        self.log_file = None
        self.open_log(events_log)
        self.routed = 0

    def open_log(self, path: str | None) -> None:
        if self.log_file:
            self.log_file.close()
            self.log_file = None
        if path:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            self.log_file = open(path, "a")  # noqa: SIM115 (kept open for the run)

    def note_session(self, session_id: str | None, domain: str | None, replica: int,
                     reason: str, inflight_before: list[int]) -> None:
        if not session_id:
            return
        prev = self.sessions_info.pop(session_id, None)
        self.sessions_info[session_id] = {
            "session_id": session_id,
            "domain": domain,
            "replica": replica,
            "reason": reason,
            "turns": (prev["turns"] if prev else 0) + 1,
            "moves": (prev["moves"] if prev else 0)
            + (1 if prev and prev["replica"] != replica else 0),
            "t": round(time.time(), 3),
            "inflight": inflight_before,
        }
        while len(self.sessions_info) > 5000:
            self.sessions_info.popitem(last=False)

    def emit(self, event: dict) -> None:
        self.recent.append(event)
        if self.log_file:
            self.log_file.write(json.dumps(event) + "\n")
            self.log_file.flush()
        for q in list(self.listeners):
            if q.qsize() < 1000:
                q.put_nowait(event)


def build_app(router: Router) -> FastAPI:
    app = FastAPI()

    @app.get("/health")
    async def health():
        return PlainTextResponse("")

    @app.get("/v1/models")
    async def models():
        r = await router.client.get(f"{router.backends[0]}/v1/models")
        return JSONResponse(r.json(), status_code=r.status_code)

    @app.get("/router/state")
    async def state():
        s = router.state
        return {
            "policy": s.policy,
            "theta": s.theta,
            "backends": router.backends,
            "inflight": s.inflight,
            "sessions_tracked": len(s.sessions),
            "routed_total": router.routed,
        }

    @app.post("/router/reset")
    async def reset(request: Request):
        body = {}
        if await request.body():
            body = await request.json()
        s = router.state
        if "policy" in body:
            if body["policy"] not in POLICIES:
                return JSONResponse({"error": f"policy must be one of {POLICIES}"}, 400)
            s.policy = body["policy"]
        if "theta" in body:
            s.theta = int(body["theta"])
        s.reset()
        router.sessions_info.clear()
        if "events_log" in body:
            router.open_log(body["events_log"])
        caches = {}
        if body.get("reset_caches"):
            for url in router.backends:
                try:
                    r = await router.client.post(f"{url}/reset_prefix_cache")
                    caches[url] = r.status_code == 200
                except httpx.HTTPError:
                    caches[url] = False
        return {"policy": s.policy, "theta": s.theta, "inflight": s.inflight,
                "cache_reset": caches}

    @app.get("/router/sessions")
    async def sessions(limit: int = 12):
        s = router.state
        info = router.sessions_info
        chats = [0] * len(router.backends)
        moved = 0
        for v in info.values():
            if 0 <= v["replica"] < len(chats):
                chats[v["replica"]] += 1
            moved += v["moves"]
        recent = list(info.values())[-max(0, min(limit, 100)):][::-1]
        return {
            "policy": s.policy,
            "theta": s.theta,
            "inflight": s.inflight,
            "chats_per_replica": chats,
            "sessions_tracked": len(info),
            "moves_total": moved,
            "recent": recent,
        }

    @app.get("/router/events")
    async def events():
        q: asyncio.Queue = asyncio.Queue()
        router.listeners.add(q)

        async def gen():
            try:
                while True:
                    ev = await q.get()
                    yield f"data: {json.dumps(ev)}\n\n"
            finally:
                router.listeners.discard(q)

        return StreamingResponse(gen(), media_type="text/event-stream")

    async def route(request: Request, path: str):
        raw = await request.body()
        session_id = request.headers.get("x-session-id")
        domain = request.headers.get("x-domain")
        if not domain:
            try:
                domain = json.loads(raw).get("model")
            except (ValueError, AttributeError):
                domain = None
        s = router.state
        before = list(s.inflight)
        d = s.choose(session_id, domain)
        router.note_session(session_id, domain, d.replica, d.reason, before)
        s.start(d.replica)
        router.routed += 1
        router.emit({
            "t": round(time.time(), 4),
            "session_id": session_id,
            "domain": domain,
            "replica": d.replica,
            "reason": d.reason,
            "policy": s.policy,
            "inflight": list(s.inflight),
        })
        headers = {k: v for k, v in request.headers.items() if k.lower() not in HOP_HEADERS}
        upstream = router.client.build_request(
            "POST", f"{router.backends[d.replica]}{path}", content=raw, headers=headers
        )
        try:
            resp = await router.client.send(upstream, stream=True)
        except httpx.HTTPError as e:
            s.finish(d.replica)
            return JSONResponse({"error": f"backend {d.replica} unreachable: {e}"}, 502)

        async def body_iter():
            try:
                async for chunk in resp.aiter_raw():
                    yield chunk
            finally:
                await resp.aclose()
                s.finish(d.replica)

        out_headers = {
            "x-replica": str(d.replica),
            "x-route-reason": d.reason,
        }
        return StreamingResponse(
            body_iter(),
            status_code=resp.status_code,
            media_type=resp.headers.get("content-type"),
            headers=out_headers,
        )

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        return await route(request, "/v1/chat/completions")

    @app.post("/v1/completions")
    async def completions(request: Request):
        return await route(request, "/v1/completions")

    @app.on_event("shutdown")
    async def shutdown():
        await router.client.aclose()
        router.open_log(None)

    return app


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backends", required=True, help="comma-separated vLLM base URLs")
    p.add_argument("--policy", choices=POLICIES, default="affinity")
    p.add_argument("--theta", type=int, default=4)
    p.add_argument("--port", type=int, default=9000)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--events-log", default=None)
    a = p.parse_args()
    router = Router(a.backends.split(","), a.policy, a.theta, a.events_log)
    uvicorn.run(build_app(router), host=a.host, port=a.port, log_level="warning",
                timeout_keep_alive=75)


if __name__ == "__main__":
    main()
