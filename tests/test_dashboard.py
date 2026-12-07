import asyncio
import json
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

from dashboard.server import (
    CounterWindow,
    DashboardRuntime,
    DemoController,
    JSONLTail,
    RollingRequests,
    Settings,
    find_replay_runs,
    is_good_request,
    parse_router_event,
    reconnecting_sse,
)

ROOT = Path(__file__).resolve().parents[1]
GRID = {
    "policies": ["static", "least_loaded", "affinity"],
    "mixes": ["50_50", "70_30", "90_10"],
    "rates_sessions_per_s": [0.8, 1.2],
    "theta": 4,
    "duration_s": 240,
    "think_mean_s": 1.0,
    "slo": {"ttft_s": 0.3, "tpot_s": 0.0471},
}


def test_hit_rate_baseline_delta_zero_queries_and_reset():
    counters = CounterWindow(30)
    counters.add(0, 100, 200)
    assert counters.rate(0) is None
    counters.add(1, 150, 300)
    assert counters.rate(1) == pytest.approx(0.5)
    zero_delta = CounterWindow(30)
    zero_delta.add(2, 150, 300)
    zero_delta.add(3, 150, 300)
    assert zero_delta.rate(3) is None
    counters.add(3, 5, 10)
    assert counters.rate(3) is None
    counters.add(4, 10, 20)
    assert counters.rate(4) == pytest.approx(0.5)


def test_slo_rule_null_tpot_status_and_boundaries():
    base = {"status": "ok", "ttft_s": 0.3, "tpot_s": 0.0471}
    assert is_good_request(base, 0.3, 0.0471)
    assert is_good_request({**base, "tpot_s": None}, 0.3, 0.0471)
    assert not is_good_request({**base, "status": "timeout"}, 0.3, 0.0471)
    assert not is_good_request({**base, "ttft_s": 0.3001}, 0.3, 0.0471)
    assert not is_good_request({**base, "tpot_s": 0.0472}, 0.3, 0.0471)


def test_rolling_window_uses_elapsed_then_fixed_divisor():
    requests = RollingRequests(10, 0.3, 0.0471, 2)
    requests.reset(started_at=100)
    assert requests.snapshot(now=101)["goodput_rps"] is None
    requests.add(
        {
            "status": "ok",
            "ttft_s": 0.2,
            "tpot_s": None,
            "replica": "1",
            "domain": "finance",
            "session_id": "s1",
        },
        completed_at=102,
    )
    early = requests.snapshot(now=104)
    assert early["goodput_rps"] == pytest.approx(0.25)
    assert early["slo_attainment"] == 1
    requests.add(
        {
            "status": "ok",
            "ttft_s": 0.2,
            "tpot_s": None,
            "replica": "1",
            "domain": "coding",
            "session_id": "s2",
        },
        completed_at=108,
    )
    later = requests.snapshot(now=115)
    assert later["goodput_rps"] == pytest.approx(0.1)
    assert later["slo_attainment"] == 1
    assert later["request_rates"][1] == pytest.approx(0.1)


def test_rolling_goodput_timeout_is_bad():
    requests = RollingRequests(10, 0.3, 0.0471, 2)
    requests.reset(started_at=0)
    requests.add(
        {"status": "ok", "ttft_s": 0.3, "tpot_s": None, "replica": 0},
        completed_at=1,
    )
    requests.add(
        {"status": "timeout", "ttft_s": None, "tpot_s": None, "replica": 1},
        completed_at=2,
    )
    result = requests.snapshot(now=4)
    assert result["goodput_rps"] == pytest.approx(0.25)
    assert result["slo_attainment"] == pytest.approx(0.5)


def test_router_event_parses_documented_pilot_format():
    sample = (
        '{"t":1733174400.125,"session_id":"session-7","domain":"finance",'
        '"replica":0,"reason":"rebalance","policy":"affinity","inflight":[5,1]}'
    )
    parsed = parse_router_event(sample)
    assert parsed["reason"] == "rebalance"
    assert parsed["inflight"] == [5, 1]


def test_sse_reconnects_and_publishes_stream_events():
    published = []
    connection_count = 0

    async def publish(kind, data):
        published.append((kind, data))

    async def sleep(_delay):
        return None

    async def source_factory(on_connected):
        nonlocal connection_count
        connection_count += 1
        await on_connected()
        yield {"t": connection_count, "session_id": None, "domain": "coding",
               "replica": 1, "reason": "static", "policy": "static", "inflight": [0, 1]}
        if connection_count == 1:
            raise ConnectionError("simulated disconnect")

    asyncio.run(
        reconnecting_sse(source_factory, publish, sleep=sleep, max_attempts=2)
    )
    assert connection_count == 2
    assert [kind for kind, _ in published].count("event") == 2
    assert any(data.get("router") == "reconnecting" for _, data in published)


def test_incomplete_replay_folders_are_skipped_with_warning(tmp_path):
    complete = tmp_path / "complete"
    incomplete = tmp_path / "incomplete"
    complete.mkdir()
    incomplete.mkdir()
    for filename in ("router_events.jsonl", "metrics.jsonl", "requests.jsonl"):
        (complete / filename).write_text("", encoding="utf-8")
    (incomplete / "requests.jsonl").write_text("", encoding="utf-8")
    with pytest.warns(UserWarning, match="Skipping incomplete replay folder"):
        runs = find_replay_runs(tmp_path)
    assert runs == [complete]


def test_replay_processes_events_requests_and_scaled_metrics(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    started_epoch = time.time() - 10
    (run_dir / "config.json").write_text(
        json.dumps(
            {
                "labels": {"policy": "affinity", "mix": "50_50", "rate": "0.8"},
                "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "router_events.jsonl").write_text(
        json.dumps(
            {
                "t": started_epoch + 0.5,
                "session_id": "s1",
                "domain": "finance",
                "replica": 0,
                "reason": "new_session",
                "policy": "affinity",
                "inflight": [1, 0],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    metric_lines = []
    for replica in range(2):
        for sample_time, hits, queries in ((0, 0, 0), (1, 5, 10)):
            metric_lines.append(
                json.dumps(
                    {
                        "t": sample_time,
                        "replica": replica,
                        "values": {
                            "running": 0,
                            "waiting": 0,
                            "kv_cache_usage": 0.1,
                            "prefix_cache_hits": hits if replica == 0 else 0,
                            "prefix_cache_queries": queries if replica == 0 else 0,
                        },
                    }
                )
            )
    (run_dir / "metrics.jsonl").write_text(
        "\n".join(metric_lines) + "\n", encoding="utf-8"
    )
    (run_dir / "requests.jsonl").write_text(
        json.dumps(
            {
                "session_id": "s1",
                "domain": "finance",
                "phase": "measure",
                "t_send": 0.1,
                "t_done": 0.5,
                "ttft_s": 0.1,
                "tpot_s": None,
                "replica": 0,
                "status": "ok",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    settings = Settings(replay=run_dir, speed=10, window=30)
    runtime = DashboardRuntime(settings, GRID)
    queue = asyncio.Queue()
    runtime.bus.add(queue)

    asyncio.run(runtime.replay())

    assert runtime.demo_status == "finished"
    assert runtime.requests.window == 3
    assert len(runtime.requests.records) == 1
    assert runtime.requests.sessions[0]["finance"] == {"s1"}
    assert runtime._hit_rates(time.monotonic())[0][0] == pytest.approx(0.5)
    assert any(queue.get_nowait()[0] == "event" for _ in range(queue.qsize()))


def test_tail_reader_handles_partial_line_and_file_growth(tmp_path):
    path = tmp_path / "requests.jsonl"
    path.write_text('{"n":1', encoding="utf-8")
    tail = JSONLTail(path)
    assert tail.read_new() == []
    with path.open("a", encoding="utf-8") as handle:
        handle.write('}\n{"n":2}\n')
    assert tail.read_new() == [{"n": 1}, {"n": 2}]
    with path.open("a", encoding="utf-8") as handle:
        handle.write('{"n":3}\n')
    assert tail.read_new() == [{"n": 3}]


class FakeResponse:
    def __init__(self, value):
        self.value = value

    def raise_for_status(self):
        return None

    def json(self):
        return self.value


class FakeClock:
    def __init__(self):
        self.value = 0.0

    def now(self):
        return self.value

    async def sleep(self, duration):
        self.value += duration


class FakeProcess:
    def __init__(self, log):
        self.log = log
        self.returncode = None
        self.finished = asyncio.Event()

    def terminate(self):
        self.log.append(("terminate", None))
        self.returncode = -15
        self.finished.set()

    def kill(self):
        self.log.append(("kill", None))
        self.returncode = -9
        self.finished.set()

    async def wait(self):
        await self.finished.wait()
        return self.returncode


class FakeProcessFactory:
    def __init__(self, log):
        self.log = log

    async def __call__(self, *args, **kwargs):
        self.log.append(("start", args))
        return FakeProcess(self.log)


class FakeClient:
    def __init__(self, log, inflight=None):
        self.log = log
        self.inflight = list(inflight or [])
        self.reset_active = 0
        self.max_reset_active = 0

    async def post(self, url, json=None, timeout=None):
        if url.endswith("/router/reset"):
            self.reset_active += 1
            self.max_reset_active = max(self.max_reset_active, self.reset_active)
            self.log.append(("reset", json))
            await asyncio.sleep(0.005)
            self.reset_active -= 1
            return FakeResponse({"inflight": [0, 0]})
        self.log.append(("cache", url))
        return FakeResponse({})

    async def get(self, url, timeout=None):
        if self.inflight:
            current = self.inflight.pop(0)
        else:
            current = [0, 0]
        self.log.append(("poll", not any(current)))
        return FakeResponse({"inflight": current})


def make_controller(tmp_path, inflight=None, drain_timeout=1.0):
    log = []
    settings = Settings(
        trace_dir=tmp_path,
        drain_timeout=drain_timeout,
        grid_path=ROOT / "configs" / "grid.yaml",
    )
    runtime = DashboardRuntime(settings, GRID)
    client = FakeClient(log, inflight)
    runtime.client = client
    clock = FakeClock()
    runtime.demo = DemoController(
        runtime,
        settings,
        process_factory=FakeProcessFactory(log),
        sleep=clock.sleep,
        clock=clock.now,
    )
    return runtime, client, log, clock


def valid_demo(policy="static"):
    return {
        "policy": policy,
        "mix": "50_50",
        "rate": 0.8,
        "duration_s": 10,
        "think_mean_s": 0.1,
        "seed": 1,
    }


def test_switch_waits_for_drain_before_reset(tmp_path):
    async def run():
        runtime, _, log, _ = make_controller(tmp_path, [[0, 0], [1, 0], [0, 0]])
        await runtime.demo.start(valid_demo())
        log.clear()
        await runtime.demo.switch({"policy": "affinity"})
        names = [name for name, _ in log]
        assert names.index("terminate") < names.index("poll")
        assert names.index("poll") < names.index("reset")
        assert names.index("reset") < names.index("cache")
        assert names.index("cache") < names.index("start")
        assert [value for name, value in log if name == "poll"] == [False, True]
        await runtime.demo.terminate_process()

    asyncio.run(run())


def test_switch_timeout_warns_and_continues(tmp_path):
    async def run():
        runtime, client, log, _ = make_controller(
            tmp_path, [[0, 0]], drain_timeout=0.25
        )
        await runtime.demo.start(valid_demo())
        client.inflight = [[1, 0]]
        log.clear()
        result = await runtime.demo.switch({"policy": "affinity"})
        assert result["warning"]
        assert "Drain timed out" in result["warning"]
        assert any(name == "reset" for name, _ in log)
        await runtime.demo.terminate_process()

    asyncio.run(run())


def test_switch_lock_serializes_concurrent_calls(tmp_path):
    async def run():
        runtime, client, _, _ = make_controller(tmp_path)
        await runtime.demo.start(valid_demo())
        await asyncio.gather(
            runtime.demo.switch({"policy": "affinity"}),
            runtime.demo.switch({"policy": "least_loaded"}),
        )
        assert client.max_reset_active == 1
        assert runtime.demo.public_state()["policy"] == "least_loaded"
        await runtime.demo.terminate_process()

    asyncio.run(run())


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def wait_for_health(url, process, timeout=8):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            return False
        try:
            response = httpx.get(url, timeout=0.3)
            if response.status_code == 200:
                return True
        except httpx.HTTPError:
            time.sleep(0.1)
    return False


def test_short_demo_and_policy_switch_with_fake_services(tmp_path):
    """Run the optional local E2E only when loopback services start successfully."""
    pytest.importorskip("fastapi")
    backend_ports = [free_port(), free_port()]
    router_port = free_port()
    backends = [
        subprocess.Popen(
            [
                sys.executable,
                "-m",
                "bench.fake_server",
                "--port",
                str(port),
                "--name",
                f"rep{index}",
            ],
            cwd=ROOT,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        for index, port in enumerate(backend_ports)
    ]
    router = None
    runtime = None
    try:
        for index, process in enumerate(backends):
            if not wait_for_health(f"http://127.0.0.1:{backend_ports[index]}/health", process):
                pytest.skip("Fake backend could not start on a free loopback port")
        router = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "router.server",
                "--backends",
                ",".join(f"http://127.0.0.1:{port}" for port in backend_ports),
                "--port",
                str(router_port),
                "--policy",
                "static",
                "--theta",
                "4",
            ],
            cwd=ROOT,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if not wait_for_health(f"http://127.0.0.1:{router_port}/health", router):
            pytest.skip("Router could not start against the fake backends")

        trace_dir = tmp_path / "traces"
        trace_dir.mkdir()
        trace = {
            "session_id": "smoke-session",
            "domain": "finance",
            "model": "finance",
            "history": "replace",
            "turns": [{"user": "hello", "max_tokens": 2}],
        }
        (trace_dir / "mix_50_50.jsonl").write_text(
            json.dumps(trace) + "\n", encoding="utf-8"
        )

        from dashboard.server import create_app

        settings = Settings(
            router=f"http://127.0.0.1:{router_port}",
            backends=tuple(f"http://127.0.0.1:{port}" for port in backend_ports),
            trace_dir=trace_dir,
            drain_timeout=5,
            grid_path=ROOT / "configs" / "grid.yaml",
        )
        app = create_app(settings)

        async def exercise():
            nonlocal runtime
            runtime = app.state.runtime
            queue = asyncio.Queue(maxsize=5000)
            runtime.bus.add(queue)
            await runtime.startup()
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://dashboard.test"
            ) as client:
                home = await client.get("/")
                assert "Routing events" in home.text
                static = await client.get("/static/app.js")
                assert static.status_code == 200
                started = await client.post("/demo/start", json=valid_demo())
                assert started.status_code == 200, started.text
                deadline = time.monotonic() + 6
                while not runtime.requests.records and time.monotonic() < deadline:
                    await asyncio.sleep(0.1)
                assert runtime.requests.records
                deadline = time.monotonic() + 4
                while time.monotonic() < deadline:
                    if any(
                        replica["hit_rate"] is not None
                        for replica in runtime.stats()["replicas"]
                    ):
                        break
                    await asyncio.sleep(0.1)
                assert runtime.stats()["goodput_rps"] is not None
                assert any(
                    replica["hit_rate"] is not None
                    for replica in runtime.stats()["replicas"]
                )
                switched = await client.post(
                    "/demo/switch", json={"policy": "affinity"}
                )
                assert switched.status_code == 200, switched.text
                assert switched.json()["policy"] == "affinity"
                messages = []
                while not queue.empty():
                    messages.append(queue.get_nowait())
                assert any(kind == "event" for kind, _ in messages)
                assert any(
                    kind == "demo_state" and data["state"] == "draining"
                    for kind, data in messages
                )
                stopped = await client.post("/demo/stop")
                assert stopped.status_code == 200, stopped.text
            await runtime.shutdown()
            runtime = None

        asyncio.run(exercise())
    except OSError as exc:
        pytest.skip(f"Could not bind fake services to free loopback ports: {exc}")
    finally:
        if runtime is not None:
            asyncio.run(runtime.shutdown())
        if router is not None and router.poll() is None:
            router.terminate()
            router.wait(timeout=5)
        for process in backends:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=5)
