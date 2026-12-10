"""Dashboard server.

Router event schema from router.server:
{"t": unix_s, "session_id": str | None, "domain": str | None,
 "replica": int, "reason": str, "policy": str, "inflight": list[int]}

The router's /router/events endpoint is live-only and can drop events when its
1,000-item listener queue is full. It does not replay its recent-event buffer.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
import sys
import tempfile
import time
import warnings
from collections import deque
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
import yaml
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from bench.metrics import tracked

ROOT = Path(__file__).resolve().parents[1]
STATIC_DIR = Path(__file__).resolve().parent / "static"
POLICIES = ("static", "least_loaded", "affinity")
DOMAINS = ("finance", "coding")
EVENT_FIELDS = {
    "t", "session_id", "domain", "replica", "reason", "policy", "inflight",
}


@dataclass(frozen=True)
class Settings:
    router: str = "http://127.0.0.1:9000"
    backends: tuple[str, ...] = (
        "http://127.0.0.1:8000",
        "http://127.0.0.1:8001",
    )
    trace_dir: Path = Path("artifacts/traces")
    window: float = 30.0
    drain_timeout: float = 30.0
    replay: tuple[Path, ...] | None = None
    speed: float = 1.0
    grid_path: Path = ROOT / "configs" / "grid.yaml"
    rates: tuple[float, ...] | None = None
    replay_start: float = 0.0
    results: Path = STATIC_DIR / "results.json"


def load_grid(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        grid = yaml.safe_load(handle)
    if not isinstance(grid, dict):
        raise ValueError(f"Grid config must contain a mapping: {path}")
    return grid


def is_good_request(record: dict[str, Any], slo_ttft: float, slo_tpot: float) -> bool:
    ttft = record.get("ttft_s")
    tpot = record.get("tpot_s")
    return (
        record.get("status") == "ok"
        and ttft is not None
        and float(ttft) <= slo_ttft
        and (tpot is None or float(tpot) <= slo_tpot)
    )


class RollingRequests:
    def __init__(
        self,
        window: float,
        slo_ttft: float,
        slo_tpot: float,
        replicas: int,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.window = window
        self.slo_ttft = slo_ttft
        self.slo_tpot = slo_tpot
        self.replicas = replicas
        self.clock = clock
        self.started_at: float | None = None
        self.records: deque[tuple[float, dict[str, Any]]] = deque()
        self.sessions: list[dict[str, set[str]]] = [
            {domain: set() for domain in DOMAINS} for _ in range(replicas)
        ]

    def reset(self, started_at: float | None = None) -> None:
        self.records.clear()
        self.sessions = [
            {domain: set() for domain in DOMAINS} for _ in range(self.replicas)
        ]
        self.started_at = self.clock() if started_at is None else started_at

    def add(self, record: dict[str, Any], completed_at: float | None = None) -> None:
        timestamp = self.clock() if completed_at is None else completed_at
        if self.started_at is None:
            self.started_at = timestamp
        self.records.append((timestamp, record))
        replica = parse_replica(record.get("replica"), self.replicas)
        domain = record.get("domain")
        session_id = record.get("session_id")
        if replica is not None and domain in DOMAINS and session_id is not None:
            self.sessions[replica][domain].add(str(session_id))

    def snapshot(self, now: float | None = None, running: bool = True) -> dict[str, Any]:
        current = self.clock() if now is None else now
        cutoff = current - self.window
        while self.records and self.records[0][0] < cutoff:
            self.records.popleft()
        if not running or not self.records or self.started_at is None:
            return {
                "goodput_rps": None,
                "slo_attainment": None,
                "request_rates": [None] * self.replicas,
                "completed": 0,
            }

        elapsed = max(0.0, current - self.started_at)
        divisor = min(self.window, elapsed)
        if divisor <= 0:
            return {
                "goodput_rps": None,
                "slo_attainment": None,
                "request_rates": [None] * self.replicas,
                "completed": 0,
            }

        records = [record for _, record in self.records]
        good = sum(
            is_good_request(record, self.slo_ttft, self.slo_tpot) for record in records
        )
        per_replica = [0] * self.replicas
        for record in records:
            replica = parse_replica(record.get("replica"), self.replicas)
            if replica is not None:
                per_replica[replica] += 1
        return {
            "goodput_rps": good / divisor,
            "slo_attainment": good / len(records),
            "request_rates": [count / divisor for count in per_replica],
            "completed": len(records),
        }

    def session_counts(self) -> list[dict[str, int]]:
        return [
            {
                "finance_sessions": len(sessions["finance"]),
                "coding_sessions": len(sessions["coding"]),
            }
            for sessions in self.sessions
        ]


def parse_replica(value: Any, replicas: int) -> int | None:
    try:
        replica = int(value)
    except (TypeError, ValueError):
        return None
    return replica if 0 <= replica < replicas else None


class CounterWindow:
    """Windowed counter deltas, with reset detection and no fabricated samples."""

    def __init__(self, window: float):
        self.window = window
        self.samples: deque[tuple[float, float, float]] = deque()

    def reset(self) -> None:
        self.samples.clear()

    def add(self, timestamp: float, hits: float | None, queries: float | None) -> None:
        if hits is None or queries is None:
            return
        hits_value, queries_value = float(hits), float(queries)
        if self.samples and (
            hits_value < self.samples[-1][1] or queries_value < self.samples[-1][2]
        ):
            self.samples.clear()
        self.samples.append((timestamp, hits_value, queries_value))
        cutoff = timestamp - self.window
        while len(self.samples) > 1 and self.samples[1][0] <= cutoff:
            self.samples.popleft()

    def deltas(self, now: float) -> tuple[float, float] | None:
        cutoff = now - self.window
        samples = [sample for sample in self.samples if sample[0] >= cutoff]
        if len(samples) < 2:
            return None
        first, last = samples[0], samples[-1]
        hit_delta = last[1] - first[1]
        query_delta = last[2] - first[2]
        if hit_delta < 0 or query_delta <= 0:
            return None
        return hit_delta, query_delta

    def rate(self, now: float) -> float | None:
        values = self.deltas(now)
        return None if values is None else values[0] / values[1]


class JSONLTail:
    """Read complete JSONL records without consuming a partial final line."""

    def __init__(self, path: Path | None = None):
        self.path = path
        self.offset = 0
        self.partial = b""

    def set_path(self, path: Path) -> None:
        self.path = path
        self.offset = 0
        self.partial = b""

    def read_new(self) -> list[dict[str, Any]]:
        if self.path is None or not self.path.exists():
            return []
        with self.path.open("rb") as handle:
            handle.seek(self.offset)
            chunk = handle.read()
            self.offset = handle.tell()
        combined = self.partial + chunk
        lines = combined.split(b"\n")
        self.partial = lines.pop()
        records = []
        for line in lines:
            if line.strip():
                records.append(json.loads(line))
        return records


def parse_router_event(line: str) -> dict[str, Any]:
    event = json.loads(line)
    if not isinstance(event, dict) or not EVENT_FIELDS.issubset(event):
        raise ValueError("Router event is missing one or more documented fields")
    return event


async def iter_sse_data(lines: AsyncIterator[str]) -> AsyncIterator[dict[str, Any]]:
    data_lines: list[str] = []
    async for line in lines:
        if line.startswith("data:"):
            data_lines.append(line[5:].lstrip())
        elif not line and data_lines:
            value = json.loads("\n".join(data_lines))
            if not isinstance(value, dict):
                raise ValueError("Router SSE data must be a JSON object")
            yield value
            data_lines.clear()
    if data_lines:
        value = json.loads("\n".join(data_lines))
        if not isinstance(value, dict):
            raise ValueError("Router SSE data must be a JSON object")
        yield value


async def reconnecting_sse(
    source_factory: Callable[[Callable[[], Any]], AsyncIterator[dict[str, Any]]],
    publish: Callable[[str, dict[str, Any]], Any],
    sleep: Callable[[float], Any] = asyncio.sleep,
    max_attempts: int | None = None,
) -> None:
    delay = 0.5
    attempts = 0
    while max_attempts is None or attempts < max_attempts:
        attempts += 1
        connected = False

        async def mark_connected() -> None:
            nonlocal connected, delay
            connected = True
            delay = 0.5
            await publish("status", {"router": "connected"})

        try:
            async for event in source_factory(mark_connected):
                if not connected:
                    await mark_connected()
                await publish("event", event)
            raise ConnectionError("Router event stream disconnected")
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await publish(
                "status", {"router": "reconnecting", "error": f"Router stream: {exc!r}"}
            )
            if max_attempts is not None and attempts >= max_attempts:
                return
            await sleep(delay)
            delay = min(delay * 2, 10.0)


class DashboardRuntime:
    def __init__(self, settings: Settings, grid: dict[str, Any]):
        self.settings = settings
        self.grid = grid
        self.bus: set[asyncio.Queue[tuple[str, dict[str, Any]]]] = set()
        self.client: httpx.AsyncClient | None = None
        self.tasks: list[asyncio.Task[Any]] = []
        self.status: dict[str, str] = {
            "router": "reconnecting",
            **{f"backend_{i}": "reconnecting" for i in range(len(settings.backends))},
        }
        self.demo_status = "idle"
        self.demo_warning: str | None = None
        self.demo_values: dict[str, Any] = {
            "policy": None,
            "mix": None,
            "rate": None,
            "theta": grid["theta"],
            "duration_s": None,
            "think_mean_s": None,
            "seed": None,
        }
        self.switch_times: list[float] = []
        self.started_at: float | None = None
        self.latest_metrics: list[dict[str, float | None] | None] = [
            None for _ in settings.backends
        ]
        self.metric_up = [False for _ in settings.backends]
        self.counter_windows = [CounterWindow(settings.window) for _ in settings.backends]
        self.metric_history: list[dict[str, Any]] = []
        self.slo_ttft = float(grid["slo"]["ttft_s"])
        self.slo_tpot = float(grid["slo"]["tpot_s"])
        self.requests = RollingRequests(
            settings.window, self.slo_ttft, self.slo_tpot, len(settings.backends)
        )
        self.tail = JSONLTail()
        self.rates = (
            [float(v) for v in settings.rates]
            if settings.rates
            else [float(v) for v in grid["rates_sessions_per_s"]]
        )
        self.demo = DemoController(self, settings)
        self.replay_task: asyncio.Task[Any] | None = None

    async def publish(self, event_type: str, data: dict[str, Any]) -> None:
        for queue in tuple(self.bus):
            if queue.full():
                try:
                    queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            queue.put_nowait((event_type, data))

    async def set_status(self, values: dict[str, str]) -> None:
        self.status.update(values)
        await self.publish("status", dict(self.status))

    def on_metrics(self, replica: int, values: dict[str, float | None], now: float) -> None:
        self.metric_up[replica] = True
        self.latest_metrics[replica] = values
        self.counter_windows[replica].add(
            now, values.get("prefix_cache_hits"), values.get("prefix_cache_queries")
        )

    def on_metrics_gap(self, replica: int) -> None:
        self.metric_up[replica] = False

    def _hit_rates(self, now: float) -> tuple[list[float | None], float | None]:
        per_replica = [
            tracker.rate(now) if self.metric_up[index] else None
            for index, tracker in enumerate(self.counter_windows)
        ]
        deltas = [
            tracker.deltas(now) if self.metric_up[index] else None
            for index, tracker in enumerate(self.counter_windows)
        ]
        if any(value is None for value in deltas):
            overall = None
        else:
            hits = sum(value[0] for value in deltas if value is not None)
            queries = sum(value[1] for value in deltas if value is not None)
            overall = hits / queries if queries > 0 else None
        return per_replica, overall

    def stats(self, now: float | None = None) -> dict[str, Any]:
        current = time.monotonic() if now is None else now
        live = self.demo_status in {"running", "draining"}
        request_stats = self.requests.snapshot(current, running=live)
        hit_rates, overall_hit_rate = self._hit_rates(current)
        session_counts = self.requests.session_counts()
        replicas = []
        for index in range(len(self.settings.backends)):
            metrics = self.latest_metrics[index] if self.metric_up[index] else None
            replicas.append(
                {
                    "replica": index,
                    **session_counts[index],
                    "request_rate": request_stats["request_rates"][index],
                    "hit_rate": hit_rates[index],
                    "running": None if metrics is None else metrics.get("running"),
                    "waiting": None if metrics is None else metrics.get("waiting"),
                    "kv_cache_usage": (
                        None if metrics is None else metrics.get("kv_cache_usage")
                    ),
                    "backend_up": self.metric_up[index],
                }
            )
        return {
            "t": time.time(),
            "window_s": self.settings.window,
            "goodput_rps": request_stats["goodput_rps"],
            "slo_attainment": request_stats["slo_attainment"],
            "completed": request_stats["completed"],
            "overall_hit_rate": overall_hit_rate,
            "replicas": replicas,
            "switch_times": list(self.switch_times),
            "policy": self.demo_values.get("policy"),
            "mix": self.demo_values.get("mix"),
            "rate": self.demo_values.get("rate"),
            "demo_state": self.demo_status,
        }

    async def stats_loop(self) -> None:
        # Live mode publishes stats from metrics_loop after each scrape; replay has no scrapes,
        # so this loop is its only source of stats.
        while True:
            await asyncio.sleep(1)
            if self.settings.replay is not None:
                await self.publish("stats", self.stats())

    async def router_source(
        self, on_connected: Callable[[], Any]
    ) -> AsyncIterator[dict[str, Any]]:
        if self.client is None:
            raise RuntimeError("HTTP client is not running")
        async with self.client.stream(
            "GET", f"{self.settings.router.rstrip('/')}/router/events", timeout=None
        ) as response:
            response.raise_for_status()
            await on_connected()
            async for event in iter_sse_data(response.aiter_lines()):
                if not EVENT_FIELDS.issubset(event):
                    raise ValueError("Router event is missing one or more documented fields")
                yield event

    async def router_loop(self) -> None:
        async def publish(event_type: str, data: dict[str, Any]) -> None:
            # Keep the router's state in self.status, so later set_status() calls from the
            # metrics loop do not overwrite "connected" with the stale initial value.
            if event_type == "status" and "router" in data:
                self.status["router"] = data["router"]
                await self.publish("status", {**self.status, **data})
            else:
                await self.publish(event_type, data)

        await reconnecting_sse(self.router_source, publish)

    async def scrape_one(self, index: int, url: str) -> None:
        if self.client is None:
            raise RuntimeError("HTTP client is not running")
        response = await self.client.get(f"{url.rstrip('/')}/metrics", timeout=3.0)
        response.raise_for_status()
        self.on_metrics(index, tracked(response.text), time.monotonic())
        await self.set_status({f"backend_{index}": "connected"})

    async def metrics_loop(self) -> None:
        while True:
            results = await asyncio.gather(
                *(
                    self.scrape_one(index, url)
                    for index, url in enumerate(self.settings.backends)
                ),
                return_exceptions=True,
            )
            for index, result in enumerate(results):
                if isinstance(result, BaseException):
                    if isinstance(result, asyncio.CancelledError):
                        raise result
                    self.on_metrics_gap(index)
                    await self.set_status({f"backend_{index}": "down"})
            sample = {
                "t": time.time(),
                "replicas": [
                    dict(values) if self.metric_up[index] and values is not None else None
                    for index, values in enumerate(self.latest_metrics)
                ],
            }
            self.metric_history.append(sample)
            self.metric_history = self.metric_history[-120:]
            await self.publish("stats", self.stats())
            await asyncio.sleep(1)

    async def tail_loop(self) -> None:
        while True:
            try:
                for record in self.tail.read_new():
                    self.requests.add(record)
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                await self.publish(
                    "status", {"error": f"Invalid loadgen request record: {exc!r}"}
                )
            await asyncio.sleep(0.1)

    async def startup(self) -> None:
        self.client = httpx.AsyncClient()
        if self.settings.replay is not None:
            self.replay_task = asyncio.create_task(self.replay_guarded())
            self.tasks.append(self.replay_task)
            self.tasks.append(asyncio.create_task(self.stats_loop()))
        else:
            self.tasks.extend(
                [
                    asyncio.create_task(self.router_loop()),
                    asyncio.create_task(self.metrics_loop()),
                    asyncio.create_task(self.tail_loop()),
                    asyncio.create_task(self.stats_loop()),
                ]
            )

    async def replay_guarded(self) -> None:
        try:
            await self.replay()
        except asyncio.CancelledError:
            raise
        except (OSError, ValueError) as exc:
            self.demo_status = "failed"
            await self.publish("status", {"replay": "error", "error": repr(exc)})
            await self.publish("demo_state", self.demo.public_state())

    async def shutdown(self) -> None:
        await self.demo.terminate_process()
        if self.tasks:
            for task in self.tasks:
                task.cancel()
            await asyncio.gather(*self.tasks, return_exceptions=True)
        if self.demo.temp_dir is not None:
            self.demo.temp_dir.cleanup()
            self.demo.temp_dir = None
        if self.client is not None:
            await self.client.aclose()
            self.client = None

    async def replay(self) -> None:
        roots = self.settings.replay
        if isinstance(roots, (str, Path)):
            roots = (Path(roots),)
        bundles = [run for root in (roots or ()) for run in find_replay_runs(Path(root))]
        if not bundles:
            self.demo_status = "failed"
            await self.publish(
                "status", {"replay": "error", "message": "No complete replay run found"}
            )
            await self.publish("demo_state", self.demo.public_state())
            return
        await self.set_status({"router": "replay"})
        for index, bundle in enumerate(bundles):
            await self.replay_one(bundle, switch=index > 0)
        self.demo_status = "finished"
        self.demo.started = False
        await self.publish("demo_state", self.demo.public_state())

    async def replay_one(self, bundle: Path, switch: bool) -> None:
        """Play one recorded run in (scaled) real time.

        Recorded times are mapped onto the wall clock as they are played, so the browser,
        which draws everything relative to "now", shows replayed events exactly like live ones.
        Several runs play back to back, with a switch marker between them (e.g. static, then
        affinity, at the same mix and load).
        """
        records = read_jsonl(bundle / "requests.jsonl")
        metrics = read_jsonl(bundle / "metrics.jsonl")
        events = [
            parse_router_event(json.dumps(row))
            for row in read_jsonl(bundle / "router_events.jsonl")
        ]
        self.demo_status = "running"
        self.started_at = time.monotonic()
        self.requests.reset(self.started_at)
        window = self.settings.window / max(self.settings.speed, 0.001)
        self.requests.window = window
        self.counter_windows = [CounterWindow(window) for _ in self.settings.backends]
        self.latest_metrics = [None for _ in self.settings.backends]
        self.metric_up = [False for _ in self.settings.backends]

        timeline: list[tuple[float, int, str, dict[str, Any]]] = []
        run_config = read_demo_config(bundle)
        event_epoch = run_config.pop("started_epoch", None)
        if event_epoch is None:
            event_epoch = min((float(row.get("t", 0)) for row in events), default=0.0)
        self.demo_values.update(run_config)
        if switch:
            self.switch_times.append(time.time())
        await self.publish("demo_state", {**self.demo.public_state(), "run": bundle.name})
        for row in events:
            timeline.append(
                (max(0.0, float(row.get("t", 0)) - event_epoch), 0, "event", row)
            )
        for row in metrics:
            timeline.append((max(0.0, float(row.get("t", 0))), 1, "metrics", row))
        for row in records:
            completion = row.get("t_done")
            if completion is None:
                completion = row.get("t_send", 0.0)
            timeline.append((max(0.0, float(completion)), 2, "request", row))
        timeline.sort(key=lambda item: (item[0], item[1]))
        start = self.settings.replay_start
        # Stop at the end of the recorded measurement window: the drain that follows only
        # holds stragglers and timeouts, which would make the last seconds look empty.
        config_path = bundle / "config.json"
        end = None
        if config_path.is_file():
            recorded = json.loads(config_path.read_text(encoding="utf-8"))
            if recorded.get("warmup") is not None and recorded.get("duration") is not None:
                end = float(recorded["warmup"]) + float(recorded["duration"])
        previous = start
        for simulated_time, _, kind, row in timeline:
            if end is not None and simulated_time > end:
                break
            if simulated_time < start and kind != "metrics":
                continue
            await asyncio.sleep(max(0.0, simulated_time - previous) / self.settings.speed)
            previous = max(previous, simulated_time)
            observed = time.monotonic()
            if kind == "event":
                await self.publish("event", {**row, "t": time.time()})
            elif kind == "request":
                self.requests.add(row, observed)
            else:
                replica = parse_replica(row.get("replica"), len(self.settings.backends))
                values = row.get("values")
                if replica is not None and isinstance(values, dict):
                    self.on_metrics(replica, values, observed)
                    await self.set_status({f"backend_{replica}": "connected"})
                elif replica is not None:
                    self.on_metrics_gap(replica)
                    await self.set_status({f"backend_{replica}": "down"})


class DemoController:
    def __init__(
        self,
        runtime: DashboardRuntime,
        settings: Settings,
        process_factory: Callable[..., Any] = asyncio.create_subprocess_exec,
        sleep: Callable[[float], Any] = asyncio.sleep,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.runtime = runtime
        self.settings = settings
        self.process_factory = process_factory
        self.sleep = sleep
        self.clock = clock
        self.lock = asyncio.Lock()
        self.process: Any = None
        self.started = False
        self.temp_dir: tempfile.TemporaryDirectory[str] | None = None
        self.run_dir: Path | None = None
        self.run_number = 0
        self.run_token = 0
        self.monitor: asyncio.Task[Any] | None = None
        self.warning: str | None = None

    def public_state(self) -> dict[str, Any]:
        return {
            "state": self.runtime.demo_status,
            **self.runtime.demo_values,
            "warning": self.warning,
            "replay": self.settings.replay is not None,
        }

    def _ensure_temp_dir(self) -> Path:
        if self.temp_dir is None:
            self.temp_dir = tempfile.TemporaryDirectory(prefix="affinity-dashboard-")
        return Path(self.temp_dir.name)

    def _new_run_dir(self) -> Path:
        path = self._ensure_temp_dir() / f"run_{self.run_number:04d}"
        self.run_number += 1
        path.mkdir(parents=True, exist_ok=True)
        self.run_dir = path
        return path

    async def _reset_router(self, policy: str, events_log: Path) -> dict[str, Any]:
        if self.runtime.client is None:
            raise RuntimeError("Dashboard HTTP client is not running")
        response = await self.runtime.client.post(
            f"{self.settings.router.rstrip('/')}/router/reset",
            json={
                "policy": policy,
                "theta": self.runtime.grid["theta"],
                "events_log": str(events_log),
            },
            timeout=10.0,
        )
        response.raise_for_status()
        return response.json()

    async def _reset_caches(self) -> list[str]:
        if self.runtime.client is None:
            raise RuntimeError("Dashboard HTTP client is not running")
        warnings_list = []
        for index, url in enumerate(self.settings.backends):
            try:
                response = await self.runtime.client.post(
                    f"{url.rstrip('/')}/reset_prefix_cache", timeout=5.0
                )
                response.raise_for_status()
            except httpx.HTTPError as exc:
                warnings_list.append(f"replica {index} cache reset failed: {exc}")
        return warnings_list

    async def _start_run(
        self,
        policy: str,
        mix: str,
        rate: float,
        duration_s: float,
        think_mean_s: float,
        seed: int,
        mark_switch: bool = False,
    ) -> None:
        run_dir = self._new_run_dir()
        self.runtime.demo_values.update(
            {
                "policy": policy,
                "mix": mix,
                "rate": rate,
                "theta": self.runtime.grid["theta"],
                "duration_s": duration_s,
                "think_mean_s": think_mean_s,
                "seed": seed,
            }
        )
        response = await self._reset_router(policy, run_dir / "router_events.jsonl")
        cache_warnings = await self._reset_caches()
        if response.get("inflight") and any(response["inflight"]):
            cache_warnings.append("router reset returned nonzero in-flight counts")
        if self.warning:
            cache_warnings.insert(0, self.warning)
        self.warning = "; ".join(cache_warnings) if cache_warnings else None
        self.runtime.demo_warning = self.warning
        if self.warning:
            await self.runtime.publish("status", {"warning": self.warning})

        self.runtime.requests.reset(self.clock())
        self.runtime.started_at = self.clock()
        self.runtime.tail.set_path(run_dir / "requests.jsonl")
        self.runtime.metric_history.clear()
        self.runtime.counter_windows = [
            CounterWindow(self.settings.window) for _ in self.settings.backends
        ]
        self.runtime.latest_metrics = [None for _ in self.settings.backends]
        self.runtime.metric_up = [False for _ in self.settings.backends]
        if mark_switch:
            self.runtime.switch_times.append(time.time())
        await self.runtime.set_status(
            {f"backend_{index}": "reconnecting" for index in range(len(self.settings.backends))}
        )
        self.run_token += 1
        token = self.run_token
        trace = self._trace_for(mix)
        command = [
            sys.executable,
            "-m",
            "bench.loadgen",
            "--trace",
            str(trace),
            "--url",
            self.settings.router,
            "--rate",
            str(rate),
            "--out",
            str(run_dir),
            "--warmup",
            "0",
            "--duration",
            str(duration_s),
            "--drain",
            "5",
            "--think-mean",
            str(think_mean_s),
            "--seed",
            str(seed),
            "--slo-ttft",
            str(self.runtime.slo_ttft),
            "--slo-tpot",
            str(self.runtime.slo_tpot),
            "--label",
            "kind=demo",
            "--label",
            f"policy={policy}",
            "--label",
            f"mix={mix}",
            "--label",
            f"rate={rate}",
        ]
        self.process = await self.process_factory(
            *command,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        self.started = True
        self.runtime.demo_status = "running"
        self.monitor = asyncio.create_task(self._monitor_process(self.process, token))
        await self.runtime.publish("demo_state", self.public_state())

    def _trace_for(self, mix: str) -> Path:
        """Recorded trace for a grid mix; for any other finance:coding split, a trace built from
        the same session pool (every session comes from the real traces, only the mix changes)."""
        recorded = self.settings.trace_dir / f"mix_{mix}.jsonl"
        if recorded.is_file() or mix in self.runtime.grid["mixes"]:
            return recorded
        path = self._ensure_temp_dir() / f"mix_{mix}.jsonl"
        if path.is_file():
            return path
        finance_pct = int(mix.split("_")[0])
        pools: dict[str, dict[tuple[str, str], dict[str, Any]]] = {"finance": {}, "coding": {}}
        for source in sorted(self.settings.trace_dir.glob("mix_*.jsonl")):
            for session in read_jsonl(source):
                domain = session.get("domain")
                if domain in pools:
                    key = (str(session.get("doc_id")), json.dumps(session.get("turns"))[:200])
                    pools[domain].setdefault(key, session)
        finance, coding = list(pools["finance"].values()), list(pools["coding"].values())
        if (finance_pct > 0 and not finance) or (finance_pct < 100 and not coding):
            raise HTTPException(422, "No recorded sessions to build that mix from")
        rng = random.Random(f"custom-{mix}")
        with path.open("w", encoding="utf-8") as handle:
            for index in range(1500):
                use_finance = rng.random() < finance_pct / 100
                session = dict(rng.choice(finance if use_finance else coding))
                session["session_id"] = f"s{index:05d}-{'fin' if use_finance else 'cod'}"
                handle.write(json.dumps(session, ensure_ascii=False) + "\n")
        return path

    async def _monitor_process(self, process: Any, token: int) -> None:
        return_code = await process.wait()
        if token == self.run_token and self.runtime.demo_status != "draining":
            self.started = False
            self.runtime.demo_status = "finished" if return_code == 0 else "failed"
            if return_code:
                self.warning = f"loadgen exited with status {return_code}"
            await self.runtime.publish("demo_state", self.public_state())

    async def start(self, body: dict[str, Any]) -> dict[str, Any]:
        async with self.lock:
            if self.settings.replay is not None:
                raise HTTPException(409, "Replay mode has disabled controls")
            if self.started or self.runtime.demo_status in {"running", "draining"}:
                raise HTTPException(409, "A demo is already running")
            values = validate_demo_values(body, self.runtime.grid, self.runtime.rates)
            self.warning = None
            try:
                self.runtime.demo_status = "draining"
                await self.runtime.publish("demo_state", self.public_state())
                drained = await self._wait_for_drain()
                if not drained:
                    self.warning = (
                        "Drain timed out; router reset may occur while requests are in flight"
                    )
                    await self.runtime.publish("status", {"warning": self.warning})
                await self._start_run(**values)
            except Exception:
                self.runtime.demo_status = "failed"
                await self.runtime.publish("demo_state", self.public_state())
                raise
            return self.public_state()

    async def terminate_process(self) -> None:
        process = self.process
        if process is None or process.returncode is not None:
            self.started = False
            return
        process.terminate()
        try:
            await asyncio.wait_for(process.wait(), timeout=5.0)
        except asyncio.TimeoutError:
            process.kill()
            await process.wait()
        self.started = False

    async def _wait_for_drain(self) -> bool:
        if self.runtime.client is None:
            raise RuntimeError("Dashboard HTTP client is not running")
        deadline = self.clock() + self.settings.drain_timeout
        while self.clock() < deadline:
            try:
                response = await self.runtime.client.get(
                    f"{self.settings.router.rstrip('/')}/router/state", timeout=5.0
                )
                response.raise_for_status()
                inflight = response.json().get("inflight", [])
                if not any(inflight):
                    return True
            except httpx.HTTPError:
                pass
            await self.sleep(min(0.5, max(0.0, deadline - self.clock())))
        return False

    async def switch(self, body: dict[str, Any]) -> dict[str, Any]:
        async with self.lock:
            if self.settings.replay is not None:
                raise HTTPException(409, "Replay mode has disabled controls")
            if not self.started:
                raise HTTPException(409, "No running demo to switch")
            old = self.runtime.demo_values
            values = validate_demo_values(
                {
                    "policy": body.get("policy", old["policy"]),
                    "mix": body.get("mix", old["mix"]),
                    "rate": body.get("rate", old["rate"]),
                    "duration_s": old["duration_s"],
                    "think_mean_s": old["think_mean_s"],
                    "seed": old["seed"],
                },
                self.runtime.grid,
                self.runtime.rates,
            )
            self.runtime.demo_status = "draining"
            await self.runtime.publish("demo_state", self.public_state())
            await self.terminate_process()
            drained = await self._wait_for_drain()
            self.warning = None if drained else (
                "Drain timed out; router reset may occur while requests are in flight"
            )
            if not drained:
                await self.runtime.publish("status", {"warning": self.warning})
            try:
                await self._start_run(**values, mark_switch=True)
            except Exception:
                self.runtime.demo_status = "failed"
                await self.runtime.publish("demo_state", self.public_state())
                raise
            return self.public_state()

    async def stop(self) -> dict[str, Any]:
        async with self.lock:
            if self.settings.replay is not None:
                raise HTTPException(409, "Replay mode has disabled controls")
            if not self.started:
                self.runtime.demo_status = "idle"
                return self.public_state()
            self.runtime.demo_status = "draining"
            await self.runtime.publish("demo_state", self.public_state())
            await self.terminate_process()
            drained = await self._wait_for_drain()
            self.warning = None if drained else (
                "Drain timed out; requests may still be in flight"
            )
            self.runtime.demo_status = "stopped"
            self.runtime.demo_values.update(
                {"policy": None, "mix": None, "rate": None}
            )
            await self.runtime.publish("demo_state", self.public_state())
            return self.public_state()


def validate_demo_values(
    body: dict[str, Any], grid: dict[str, Any], rates: list[float] | None = None
) -> dict[str, Any]:
    policy = body.get("policy")
    mix = body.get("mix")
    try:
        rate = float(body.get("rate"))
        duration_s = float(body.get("duration_s", grid["duration_s"]))
        think_mean_s = float(body.get("think_mean_s", grid["think_mean_s"]))
        seed = int(body.get("seed", 0))
    except (TypeError, ValueError) as exc:
        raise HTTPException(422, "rate, duration_s, think_mean_s and seed must be numeric") from exc
    if policy not in grid["policies"]:
        raise HTTPException(422, "Unknown routing policy")
    custom = isinstance(mix, str) and re.fullmatch(r"(\d{1,3})_(\d{1,3})", mix)
    if mix not in grid["mixes"] and not (
        custom and int(custom[1]) + int(custom[2]) == 100
    ):
        raise HTTPException(422, "Mix must be a grid mix or finance_coding summing to 100")
    allowed = rates if rates is not None else [float(v) for v in grid["rates_sessions_per_s"]]
    max_rate = float(grid.get("demo_max_rate", max(allowed) * 1.5))
    if not 0 < rate <= max_rate:
        raise HTTPException(422, f"Rate must be between 0 and {max_rate:g} sessions/s")
    if duration_s <= 0 or think_mean_s < 0:
        raise HTTPException(422, "duration_s must be positive and think_mean_s nonnegative")
    return {
        "policy": policy,
        "mix": mix,
        "rate": rate,
        "duration_s": duration_s,
        "think_mean_s": think_mean_s,
        "seed": seed,
    }


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON in {path}:{line_number}") from exc
    return rows


def find_replay_runs(root: Path | None) -> list[Path]:
    if root is None:
        return []
    required = ("router_events.jsonl", "metrics.jsonl", "requests.jsonl")

    def complete(path: Path) -> bool:
        missing = [name for name in required if not (path / name).is_file()]
        if missing:
            warnings.warn(
                f"Skipping incomplete replay folder {path}: missing {', '.join(missing)}",
                UserWarning,
                stacklevel=2,
            )
            return False
        return True

    if not root.is_dir():
        warnings.warn(
            f"Skipping incomplete replay folder {root}: not a directory", stacklevel=2
        )
        return []
    if any((root / name).is_file() for name in required):
        return [root] if complete(root) else []
    runs = []
    for path in sorted(child for child in root.iterdir() if child.is_dir()):
        if complete(path):
            runs.append(path)
    return runs


def read_demo_config(run_dir: Path) -> dict[str, Any]:
    config_path = run_dir / "config.json"
    if not config_path.exists():
        return {}
    with config_path.open(encoding="utf-8") as handle:
        config = json.load(handle)
    labels = config.get("labels", {})
    result = {
        "policy": labels.get("policy"),
        "mix": labels.get("mix"),
        "rate": float(labels["rate"]) if labels.get("rate") is not None else None,
    }
    started_at = config.get("started_at")
    if started_at:
        try:
            result["started_epoch"] = datetime.fromisoformat(started_at).timestamp()
        except ValueError as exc:
            raise ValueError(f"Invalid started_at in {config_path}") from exc
    return result


def create_app(settings: Settings | None = None) -> FastAPI:
    configured = settings or Settings()
    grid = load_grid(configured.grid_path)
    runtime = DashboardRuntime(configured, grid)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await runtime.startup()
        try:
            yield
        finally:
            await runtime.shutdown()

    app = FastAPI(title="Affinity Router Dashboard", lifespan=lifespan)
    app.state.runtime = runtime
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/", response_class=HTMLResponse)
    async def index() -> str:
        return (STATIC_DIR / "index.html").read_text(encoding="utf-8")

    @app.get("/config")
    async def config() -> dict[str, Any]:
        return {
            "policies": grid["policies"],
            "mixes": grid["mixes"],
            "rates": runtime.rates,
            "max_rate": max(runtime.rates) * 1.5,
            "theta": grid["theta"],
            "slo_ttft": grid["slo"]["ttft_s"],
            "slo_tpot": grid["slo"]["tpot_s"],
            "window": configured.window,
            "replay": configured.replay is not None,
            "speed": configured.speed,
        }

    @app.get("/routing-table")
    async def routing_table() -> dict[str, Any]:
        # Live view of the router's session table (chat -> GPU); not available in replay.
        if configured.replay is not None or runtime.client is None:
            return {"available": False, "why": "replay"}
        try:
            r = await runtime.client.get(
                f"{configured.router.rstrip('/')}/router/sessions", params={"limit": 12},
                timeout=2.0,
            )
            r.raise_for_status()
        except httpx.HTTPError:
            return {"available": False, "why": "router"}
        return {"available": True, **r.json()}

    @app.get("/results")
    async def results() -> Any:
        # Measured grid results exported by `python -m dashboard.export_results`.
        if not configured.results.is_file():
            raise HTTPException(
                404, "No results file; run python -m dashboard.export_results first"
            )
        return json.loads(configured.results.read_text(encoding="utf-8"))

    @app.post("/chat")
    async def chat(body: dict[str, Any]) -> StreamingResponse:
        """Send one chat turn through the router and stream back what happened to it.

        Server-sent events: `routed` (GPU and router decision, as soon as the router answers),
        `token` (each generated text chunk), `done` (TTFT, per-token time, prompt / cached /
        generated token counts). The session id stays fixed for a conversation, so the router
        can keep it on the GPU that already holds its prefix in cache.
        """
        if configured.replay is not None:
            raise HTTPException(409, "Chat needs the live router; it is off in replay mode")
        domain = body.get("domain")
        if domain not in DOMAINS:
            raise HTTPException(422, "domain must be finance or coding")
        session_id = str(body.get("session_id") or "")
        if not re.fullmatch(r"chat-[A-Za-z0-9-]{1,48}", session_id):
            raise HTTPException(422, "session_id must look like chat-<id>")
        messages = body.get("messages")
        if (
            not isinstance(messages, list) or not messages or len(messages) > 24
            or not all(
                isinstance(m, dict) and m.get("role") in ("user", "assistant")
                and isinstance(m.get("content"), str) for m in messages
            )
            or sum(len(m["content"]) for m in messages) > 24000
        ):
            raise HTTPException(422, "messages: 1-24 user/assistant turns, 24k characters max")
        try:
            max_tokens = max(1, min(int(body.get("max_tokens", 256)), 512))
        except (TypeError, ValueError) as exc:
            raise HTTPException(422, "max_tokens must be an integer") from exc
        if runtime.client is None:
            raise HTTPException(503, "Dashboard HTTP client is not running")
        payload = {
            "model": domain,
            "messages": [{"role": m["role"], "content": m["content"]} for m in messages],
            "max_tokens": max_tokens,
            "temperature": 0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        headers = {"X-Session-Id": session_id, "X-Domain": domain}
        router_url = configured.router.rstrip("/")

        async def relay() -> AsyncIterator[str]:
            sent = time.perf_counter()
            first = None
            chunks = 0
            usage: dict[str, Any] = {}
            policy = runtime.demo_values.get("policy")
            if policy is None:
                try:
                    state = await runtime.client.get(f"{router_url}/router/state", timeout=3.0)
                    policy = state.json().get("policy")
                except (httpx.HTTPError, ValueError):
                    policy = None
            try:
                async with runtime.client.stream(
                    "POST", f"{router_url}/v1/chat/completions",
                    json=payload, headers=headers, timeout=120.0,
                ) as response:
                    yield _sse_message("routed", {
                        "replica": response.headers.get("x-replica"),
                        "reason": response.headers.get("x-route-reason"),
                        "policy": policy,
                        "route_ms": round((time.perf_counter() - sent) * 1000, 1),
                    })
                    if response.status_code != 200:
                        text = (await response.aread())[:300].decode("utf-8", "replace")
                        yield _sse_message("failed", {"error": f"HTTP {response.status_code}: {text}"})
                        return
                    async for line in response.aiter_lines():
                        if not line.startswith("data: ") or line == "data: [DONE]":
                            continue
                        message = json.loads(line[6:])
                        if message.get("usage"):
                            usage = message["usage"]
                        for choice in message.get("choices") or []:
                            text = (choice.get("delta") or {}).get("content")
                            if text:
                                now = time.perf_counter()
                                if first is None:
                                    first = now
                                    yield _sse_message("first", {"ttft_s": round(now - sent, 4)})
                                chunks += 1
                                yield _sse_message("token", {"text": text})
            except (httpx.HTTPError, json.JSONDecodeError) as exc:
                yield _sse_message("failed", {"error": f"{type(exc).__name__}: {exc}"[:300]})
                return
            done = time.perf_counter()
            generated = usage.get("completion_tokens") or chunks
            details = usage.get("prompt_tokens_details") or {}
            yield _sse_message("done", {
                "ttft_s": None if first is None else round(first - sent, 4),
                "e2e_s": round(done - sent, 4),
                "tpot_s": (
                    round((done - first) / (generated - 1), 5)
                    if first is not None and generated and generated > 1 else None
                ),
                "prompt_tokens": usage.get("prompt_tokens"),
                "cached_tokens": details.get("cached_tokens"),
                "output_tokens": generated,
                "slo_ttft_s": runtime.slo_ttft,
                "slo_tpot_s": runtime.slo_tpot,
            })

        return StreamingResponse(relay(), media_type="text/event-stream")

    @app.get("/stream")
    async def stream() -> StreamingResponse:
        queue: asyncio.Queue[tuple[str, dict[str, Any]]] = asyncio.Queue(maxsize=5000)
        runtime.bus.add(queue)

        async def messages() -> AsyncIterator[str]:
            try:
                yield _sse_message("status", dict(runtime.status))
                yield _sse_message("demo_state", runtime.demo.public_state())
                while True:
                    event_type, data = await queue.get()
                    yield _sse_message(event_type, data)
            finally:
                runtime.bus.discard(queue)

        return StreamingResponse(messages(), media_type="text/event-stream")

    @app.post("/demo/start")
    async def demo_start(body: dict[str, Any]) -> dict[str, Any]:
        return await runtime.demo.start(body)

    @app.post("/demo/switch")
    async def demo_switch(body: dict[str, Any]) -> dict[str, Any]:
        return await runtime.demo.switch(body)

    @app.post("/demo/stop")
    async def demo_stop() -> dict[str, Any]:
        return await runtime.demo.stop()

    @app.get("/demo/state")
    async def demo_state() -> dict[str, Any]:
        return runtime.demo.public_state()

    return app


def _sse_message(event_type: str, data: dict[str, Any]) -> str:
    return f"event: {event_type}\ndata: {json.dumps(data, separators=(',', ':'))}\n\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    default_data = Path(os.environ.get("AR_DATA", "artifacts"))
    parser = argparse.ArgumentParser(description="Live and replay Affinity Router dashboard")
    parser.add_argument("--router", default="http://127.0.0.1:9000")
    parser.add_argument(
        "--backends",
        default="http://127.0.0.1:8000,http://127.0.0.1:8001",
    )
    parser.add_argument("--port", type=int, default=9100)
    parser.add_argument(
        "--host", default="127.0.0.1",
        help="bind address; keep 127.0.0.1 and reach it through an SSH tunnel",
    )
    parser.add_argument(
        "--rates", type=float, nargs="+",
        help="offered loads (sessions/s) the controls allow; default: the grid's rates",
    )
    parser.add_argument("--trace-dir", type=Path, default=default_data / "traces")
    parser.add_argument("--window", type=float, default=30)
    parser.add_argument("--drain-timeout", type=float, default=30)
    parser.add_argument(
        "--replay", type=Path, nargs="+",
        help="recorded run folder(s); several play back to back with a switch marker",
    )
    parser.add_argument(
        "--replay-start", type=float, default=0.0,
        help="skip this many seconds at the start of each replayed run (e.g. 30 = warmup)",
    )
    parser.add_argument("--results", type=Path, default=STATIC_DIR / "results.json")
    parser.add_argument("--speed", type=float, default=1)
    parser.add_argument("--grid", type=Path, default=ROOT / "configs" / "grid.yaml")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    import uvicorn

    args = parse_args(argv)
    if args.window <= 0 or args.drain_timeout <= 0 or args.speed <= 0 or args.replay_start < 0:
        raise SystemExit("--window, --drain-timeout and --speed must be positive")
    settings = Settings(
        router=args.router,
        backends=tuple(value for value in args.backends.split(",") if value),
        trace_dir=args.trace_dir,
        window=args.window,
        drain_timeout=args.drain_timeout,
        replay=tuple(args.replay) if args.replay else None,
        rates=tuple(args.rates) if args.rates else None,
        replay_start=args.replay_start,
        results=args.results,
        speed=args.speed,
        grid_path=args.grid,
    )
    uvicorn.run(create_app(settings), host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
