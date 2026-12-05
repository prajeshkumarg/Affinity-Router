# Live Demo Plan (Dec 10 presentation)

Goal: show in class, live, that affinity routing keeps the prefix cache and holds the SLO where
least-loaded does not. The demo runs on a **GCP VM** we control, not on NYU HPC, so the cluster
queue, idle shutdowns or OOD cannot break it. It is a demo, not a measurement: every number in
the report still comes from the HPC grid.

## What the audience sees (2–3 minutes)

1. Dashboard open, live traffic at a 50:50 mix near capacity (the setting where the pilot showed
   the biggest gap), router on **least_loaded**: requests flow to both GPUs, cache hit rate sits
   around 55%, TTFT p95 above the SLO line, SLO attainment drops.
2. Click **affinity**: within ~30 s the cache hit rate climbs to ~75%, TTFT falls under the SLO line,
   attainment recovers. Same GPUs, same traffic, only the routing changed.
3. Click **static** and push the mix: one GPU saturates while the other idles.
4. Switch to the results tab: the grid plots from HPC (goodput and attainment vs. rate, crossover).

## Architecture on the VM

```
laptop browser ──SSH tunnel──► VM :8080  dashboard (static page + small API)
                                  │
             demo traffic driver ─┼─► router :9000 ──► vLLM :8000 (GPU 0)
             (continuous, rate/mix │                └─► vLLM :8001 (GPU 1)
              adjustable live)     │
                                  ├── /router/events (SSE: every routing decision)
                                  ├── vLLM /metrics (in flight, KV usage, prefix-cache counters)
                                  └── driver completions (TTFT, TPOT, cached tokens per request)
```

Everything binds to `127.0.0.1` on the VM; the laptop reaches it only through the SSH tunnel
(`gcloud compute ssh <vm> -- -L 8080:127.0.0.1:8080`). Nothing is exposed publicly.

## New pieces to build

| Piece | What it does |
|---|---|
| `demo/traffic.py` | Continuous version of `bench.loadgen`: runs until stopped, rate and mix changeable live through a small HTTP control API (`POST /control {"rate", "mix"}`), emits one event per finished request (domain, replica, TTFT, TPOT, cached tokens, met SLO). Reuses loadgen's session logic and the existing traces. |
| `demo/server.py` | Serves the dashboard page; proxies the router's `/router/events`, the driver's completion events and both vLLM `/metrics` to the page as one SSE stream; forwards control actions (policy via `/router/reset` without cache reset, rate/mix to the driver). |
| `demo/static/index.html` | The dashboard (single page, no build step). |
| `scripts/gcp/*.sh` | `create_vm.sh`, `setup_vm.sh`, `start_demo.sh`, `stop_vm.sh`. |

The router, vLLM launcher flags, adapters and traces are reused unchanged.

## Dashboard panels

- **Request flow:** two lanes (GPU 0 / GPU 1); each request is a dot colored by domain, outlined
  when most of its prompt was a cache hit. Makes scattering vs. stickiness visible at a glance.
- **Per-GPU gauges:** requests in flight, KV-cache usage.
- **Rolling charts (last 60 s):** cache hit rate, TTFT p50/p95 with the SLO line (0.30 s),
  SLO attainment %, completed req/s.
- **Controls:** policy buttons (static / least_loaded / affinity), rate slider, mix selector
  (50:50 / 70:30 / 90:10), current policy shown large.
- **Results tab:** final grid plots exported from the analysis (PNG/SVG).

## GCP setup

| Option | Machine | Notes |
|---|---|---|
| **A (preferred)** | `a2-highgpu-2g`, 2× A100 40GB | Same GPUs as the experiment, so the SLO and rates carry over. Roughly $7/h on demand; A100 quota is the hard part. |
| B (fallback) | `g2-standard-24`, 2× L4 24GB | Cheaper (roughly $2/h) and easier quota. 8B bf16 leaves only ~5 GB KV per GPU, so lower rates; re-run calibration's baseline on it to set a demo SLO. |

Check current prices in the GCP pricing calculator; use the course credits if available.

- **Quota first:** new projects have GPU quota 0. Request `NVIDIA_A100_GPUS` = 2 (and
  `NVIDIA_L4_GPUS` = 2 as backup) in the region now; approval can take a day or more.
- **Image:** a GCP Deep Learning VM image with NVIDIA drivers; Python env from
  `env/requirements.lock.txt` (same vLLM 0.34.0); boot disk ≥ 200 GB.
- **Data onto the VM:** adapters + traces from `handover.tgz` (scp); base model via
  `python -m finetune.download --skip-datasets` with an HF token (Llama 3.1 access).
- **On demand, not spot,** for rehearsal and class: a spot preemption mid-demo would end it.
- **Stop (don't delete) between sessions:** the disk keeps the model and vLLM's compile cache,
  so a restart is ~3 min, not a full setup. Delete after Dec 10.
- Start the VM ~30 min before class; `start_demo.sh` brings up both vLLM replicas, the router,
  the driver and the dashboard, then checks health.

## Timeline

| When | Milestone |
|---|---|
| Dec 3 | GPU quota requested (A100 ×2, L4 ×2) |
| Dec 5–6 | `demo/traffic.py`, `demo/server.py`, dashboard built and tested on the fake server (`bench.fake_server`, no GPU) |
| Dec 7 | VM created and set up; demo running end to end on real GPUs |
| Dec 8 | Tune demo rate/mix so the policy switch is clearly visible; record the **backup video** of the full demo |
| Dec 9 | Full rehearsal from a cold start; grid plots added to the results tab |
| Dec 10 | Start VM before class; present; stop VM |

## Risks and fallbacks

| Risk | Fallback |
|---|---|
| GPU quota not granted in time | L4 option; if neither, show the recorded video (record it from an HPC run via OOD port forwarding if needed) |
| Classroom Wi-Fi / SSH tunnel fails | Recorded video on the laptop, no network needed |
| Effect not visible live at the chosen rate | Pre-pick the setting from the pilot (50:50 near 2.4 sessions/s on A100) and rehearse it; the dashboard's rolling window must be short enough (~30–60 s) to show the change |
| VM left running | `stop_vm.sh` after every session; set a billing budget alert |
