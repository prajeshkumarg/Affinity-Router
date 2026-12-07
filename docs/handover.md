# Handover: Status, Results and Next Steps (Dec 4, 2026)

Phases 0–4 are done and tested on 2× A100. This page is everything needed to pick up phases 5–8:
what exists, what the numbers are, what's in `handover.tgz`, how to set up, and what's left.

## 1. Status

| Phase | Status | Where |
|---|---|---|
| 0 Environment + vLLM serving (1 and 2 GPUs) | ✅ | `env/`, `slurm/serve.sh`, `slurm/smoke_vllm.sbatch` |
| 1 Adapters (QLoRA finance + coding) + eval | ✅ | `finetune/`, `configs/finetune/`, `slurm/train.sbatch`, `slurm/eval.sbatch` |
| 2 Workload traces (3 mixes × 1,500 sessions) | ✅ | `workload/build_traces.py`, `configs/workload.yaml` |
| 3 Load generator + calibration | ✅ | `bench/loadgen.py`, `bench/summary.py`, `bench/calibrate.py` |
| 4 Affinity Router + pilot | ✅ | `router/`, `tests/test_policies.py`, `bench/pilot.py`, `slurm/router_pilot.sbatch` |
| 5 Full grid | ⬜ | start from `bench/pilot.py` |
| 6 Analysis | ⬜ | run folders documented in `docs/run-format.md` |
| 7 Dashboard | ⬜ | router event stream at `GET /router/events` |
| 8 Report + presentation (Dec 10) | ⬜ | |

## 2. Fixed setup (do not change for the grid)

| Item | Value |
|---|---|
| Base model | `meta-llama/Llama-3.1-8B-Instruct`, bf16 |
| Adapters | `finance-r8-s750`, `coding-r8-s750` (QLoRA rank 8, 750 steps) |
| Serving | vLLM 0.34.0, one replica per A100 40GB, both adapters on both replicas, prefix caching on, max length 8192, `--generation-config vllm` |
| Policies | `static` (finance→GPU 0, coding→GPU 1), `least_loaded`, `affinity` (θ = 4) |
| SLO | TTFT ≤ 0.30 s, TPOT ≤ 0.0471 s (5× / 3× unloaded medians) |
| Rates | 0.8, 1.2, 1.6, 2.0, 2.4, 3.2 sessions/s |
| Mixes | 50:50, 70:30, 90:10 (finance:coding, by session) |
| Run lengths | warm-up 30 s, measure 240 s, drain 60 s, think time mean 1 s, 3 repeats |

All of this is in `configs/grid.yaml`.

## 3. Results so far

### Adapter eval (held-out data, greedy, served through vLLM)

| Model | Sentiment acc | Sentiment F1 | ConvFinQA acc | HumanEval pass@1 |
|---|---|---|---|---|
| base | 0.610 | 0.648 | 0.564 | **0.689** |
| finance | **0.740** | **0.796** | **0.869** | 0.610 |
| coding | 0.620 | 0.656 | 0.584 | 0.628 |

The finance adapter clearly works (+13 sentiment, +31 ConvFinQA). The coding adapter did **not**
beat base on HumanEval; report it as a limitation (Llama 3.1 Instruct is already strong at code;
the Magicoder fine-tune mostly changed style). It does not affect the routing result: same rank,
same serving cost.

### Traces

| | Finance | Coding |
|---|---|---|
| Source | ConvFinQA conversations (3,452) | Python stdlib excerpts (1,401) |
| First prompt (mean / p95) | 1,128 / 1,667 tokens | 2,261 / 3,028 tokens |
| Turns / session | 3.6 | 4.5 |
| Output cap | 64 | 256 |
| Turn-to-turn prefix reuse | 98% | (closed loop: real replies appended) |

### Calibration (1× A100, no router)

Unloaded TTFT p50 0.060 s, TPOT p50 0.0157 s. Capacity ~1 session/s per replica
(SLO attainment 0.96 at 0.5, 0.92 at 1.0, 0.85 at 1.5, 0.28 at 2.0). Even unloaded, ~4% of
requests miss TTFT: cold first turns (2–3k uncached tokens) take 0.25–0.5 s. So cache misses cost
SLO; say this in the report.

### Router pilot (2× A100, one 90 s run per cell)

| Rate | Mix | static att. | least_loaded att. | affinity att. | cache hit (s / ll / aff) |
|---|---|---|---|---|---|
| 1.6 | 50:50 | 0.92 | 0.80 | 0.92 | 0.76 / 0.57 / 0.77 |
| 1.6 | 70:30 | 0.98 | 0.90 | 0.98 | 0.75 / 0.58 / 0.76 |
| 1.6 | 90:10 | 0.98 | 0.98 | 0.98 | 0.73 / 0.56 / 0.72 |
| 2.4 | 50:50 | 0.71 | 0.67 | **0.86** | 0.75 / 0.55 / 0.75 |
| 2.4 | 70:30 | 0.95 | 0.85 | 0.94 | 0.76 / 0.55 / 0.75 |
| 2.4 | 90:10 | 0.96 | 0.94 | **0.98** | 0.74 / 0.56 / 0.73 |

Takeaways to confirm with the full grid:
- Least-loaded scatters sessions and loses ~25% of cache hits; it is last on SLO attainment everywhere.
- Affinity keeps static's cache hit rate and balances load, so it wins or ties everywhere.
- Static's weak spot is unbalanced **work**, not unbalanced session counts: coding sessions are much
  heavier, so at 50:50 the coding GPU overloads while the finance GPU idles. Check with `by_replica`.
- Affinity rebalanced on only 0–2.7% of follow-up turns (only at 50:50). Its advantage is
  "least-loaded placement for new sessions, then sticky", so θ is fixed, not swept.

**Caveat:** the pilot's absolute goodput column is unreliable. The load generator then shared one
random stream between arrivals and think times, so policies saw slightly different traffic. Fixed
in `0763c88`; every policy now gets identical arrivals. Use **SLO attainment** as the headline
metric, goodput next to it.

## 4. What's in `handover.tgz`

| Path | What |
|---|---|
| `adapters/finance/finance-r8-s750/`, `adapters/coding/coding-r8-s750/` | Trained adapters (+ `train_meta.json`, loss history, samples). Use these exact files. |
| `traces/mix_{50_50,70_30,90_10}.jsonl`, `traces/stats.json` | The traffic every run replays |
| `calibration/<ts>/` | `calibration.json`, `grid.yaml`, one run folder per sweep point |
| `pilot/<ts>/` | `pilot.md`, `pilot.json`, 18 run folders (requests, metrics, router events) |
| `eval/<ts>/` | `table.md`, `results.json`, per-sample outputs |

Not included (build or download yourself): overlay, base model weights, HF/vLLM caches, checkpoints.

## 5. Setup on your own account

1. **Llama 3.1 access:** request it at <https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct>
   (Llama 3 approval does not cover 3.1). Wait for ACCEPTED at
   <https://huggingface.co/settings/gated-repos>, then create a read token.
2. **Clone** to `/scratch/<netid>/Affinity-Router` and follow `docs/setup-hpc.md` step 0:
   25 GB overlay, `bash env/setup_overlay.sh` (installs from `env/requirements.lock.txt`, so you get
   vLLM 0.34.0 like the existing runs), `hf auth login`.
3. **Base model:** `python -m finetune.download --skip-datasets` (inside the env; ~16 GB).
4. **Unpack the handover:**
   ```bash
   cd artifacts && tar xzf /path/to/handover.tgz
   ln -sfn finance-r8-s750 adapters/finance/current
   ln -sfn coding-r8-s750 adapters/coding/current
   ```
5. **Check the setup** on 2× A100:
   ```bash
   sbatch -p c24m170-a100-2 --gres=gpu:2 --cpus-per-task=16 --mem=128G slurm/smoke_vllm.sbatch 2
   ```
   Expect `PASS` on ports 8000 and 8001.

## 6. Cluster gotchas (learned the hard way)

- GPU partitions **require** `--gres=gpu:N` (`gpu:2` on `c24m170-a100-2`), or Slurm says the partition is invalid.
- `srun` from inside an interactive OOD session tries to reuse that session's job and fails; submit GPU work with `sbatch`.
- First vLLM start takes ~5 min (compile); later ~2.5 min (cache in `artifacts/vllm_cache`).
- GPU jobs run offline (`HF_HUB_OFFLINE=1`); download everything first.
- The PyTorch build is CUDA 13; the A100 nodes' driver (610) supports it.
- `--enable-prompt-tokens-details` makes vLLM report cached tokens per request; per-replica hit rates also come from `/metrics` (`replica_cache_hit_rate` in `summary.json`).

## 7. Remaining work

**Phase 5, grid driver.** `bench/grid.py` reads `configs/grid.yaml`, loops policy × mix × rate × repeat,
and skips only complete run folders whose saved settings match. Submit `slurm/grid.sbatch` once per
mix on `c24m170-a100-2`; each job starts replicas and the router once. Repeat index seeds the
arrival and think-time streams, so policies within a repeat see identical traffic. Cache-reset
failures are recorded and later runs continue; the job exits nonzero if any run fails.

`--session-stride N` offsets each repeat's trace sessions by `N` per repeat index, after checking
that the selected traces contain enough sessions. `--order repeat-outer` completes each repeat
before starting the next; `--order mix-outer` groups runs by mix.

Run a short fake-server check before the cluster pilot. For the one-repeat short-duration pilot,
submit the Slurm script once for each mix with arguments like
`50_50 1 30 90 60 /path/to/artifacts/pilot-grid`; then submit full runs with just the mix argument
to use the configured 3 repeats and full durations. The default result root is `artifacts/runs`.

Size: 6 rates × 3 mixes × 3 policies × 3 repeats = 162 runs × ~5.5 min ≈ 15 node-hours ≈ 30 GPU-hours.

**Phase 6, analysis.** From run folders (`docs/run-format.md`), measure phase only:
- SLO attainment and goodput vs. rate, one panel per mix, one line per policy, error bars over repeats;
- the crossover: where affinity beats static, and by how much;
- cache hit rate per policy and mix; TTFT p95/p99 vs. rate;
- per-replica load (`by_replica`, metrics `running`) to show static's work imbalance.

**Phase 7, dashboard.** Live routing view from `GET /router/events` (SSE), plus `/metrics` of both replicas.

**Phase 8, report + slides.** Setup, adapters + eval, workload, calibration/SLO, router design, results, limitations.

Build phases 5–7 against the fake server first, no GPU needed:
```bash
python -m bench.fake_server --port 8000 --name rep0 &
python -m bench.fake_server --port 8001 --name rep1 &
python -m router.server --backends http://127.0.0.1:8000,http://127.0.0.1:8001 --port 9000 &
python -m bench.grid --router http://127.0.0.1:9000 --rates 3 --mixes 50_50 --repeats 1 --warmup 2 --duration 10 --drain 5 --kind pilot
```
(`AR_DATA` must point at a folder with `traces/`.)

## 8. Repo map

```
env/        paths.sh (all locations), setup_overlay.sh, requirements.lock.txt
finetune/   download, prepare_data, train_lora, eval_adapters
workload/   build_traces
bench/      loadgen, summary, metrics, calibrate, pilot, fake_server, smoke_vllm
router/     policies (pure logic), server (proxy + events)
tests/      test_policies.py  (python -m pytest -q)
slurm/      common.sh, serve.sh (start_vllm / start_router), *.sbatch
configs/    finetune/*.yaml, workload.yaml, grid.yaml
docs/       proposal, architecture, dev-plan, setup-hpc, run-format, handover
artifacts/  (git-ignored) overlay, model, data, adapters, traces, runs
```
