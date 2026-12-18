# Affinity-Router

**Static split vs. shared pool for multi-LoRA LLM serving on two GPUs.**
NYU *Cloud and Machine Learning*, Fall 2026 (Prof. Lee). Prajesh Kumar Ganesh Kumar and Shashaank R.

📄 **Final report:** [docs/report/Affinity-Router_Report.pdf](docs/report/Affinity-Router_Report.pdf)

## The question

One base model (Llama 3.1 8B Instruct) with two fine-tuned LoRA adapters, finance and coding, served on two A100 GPUs. Should each GPU serve one domain (**static split**), or should both GPUs serve both adapters behind a router (**shared pool**)? And does the winner flip as the finance:coding traffic mix changes?

We compare three routing policies under one latency SLO (TTFT ≤ 0.30 s and TPOT ≤ 47.1 ms):

| Policy | Rule |
|---|---|
| **static** | finance → GPU 0, coding → GPU 1 |
| **least_loaded** | GPU with fewer requests in flight (ties round-robin) |
| **affinity** | new chat → less busy GPU; follow-up turn → the GPU holding its prefix cache, unless that GPU has more than θ = 4 more requests in flight than the other, then move |

## Results (measured on 2× A100, NYU HPC)

304 runs, 554,196 measured requests, 5 mixes × 6–8 loads × 3 repeats, plus 54 single-GPU runs.

- **Affinity meets or beats static at every mix.** By paired t-test over repeats it is significantly better in 16 of 34 cells and worse in 2 (70:30, by 0.9 points). The winner never flips to static.
- **Biggest gap on coding-heavy traffic:** at 10:90 and 1.6 new chats/s, 86% of requests meet the SLO with affinity versus 15% with static (+71 points).
- **Static strands a GPU:** coding sessions carry far more work, so the coding GPU queues hundreds of requests while the finance GPU idles. All 4,003 timeouts happened under static.
- **Least-loaded loses the prefix cache:** 44% of its follow-ups land on the other GPU, so it serves 52% of prompt tokens from cache versus 76% for affinity.
- **Scaling:** at 50:50, two GPUs give 1.83× the capacity of one with affinity, 1.48× with static and 0.99× with least-loaded.

Capacity: the highest tested load with ≥ 90% SLO attainment, in new chats/s. The cost column uses Google Cloud `a2-highgpu-2g` at $7.35/h on demand.

| Mix (finance:coding) | Affinity | Static | Least-loaded | Cost per 1,000 chats (affinity / static) |
|---|---|---|---|---|
| 10:90 | **1.2** | 0.4 | 0.4 | $1.70 / $5.10 |
| 30:70 | **1.6** | 0.8 | 0.4 | $1.28 / $2.55 |
| 50:50 | **2.0** | 1.6 | 0.8 | $1.02 / $1.28 |
| 70:30 | **3.2** | **3.2** | 1.6 | $0.64 / $0.64 |
| 90:10 | **4.8+** | 4.0 | 3.2 | ≤$0.43 / $0.51 |

**Beyond two GPUs (simulated, not measured):** a discrete-event simulator, calibrated on the 1-GPU runs and validated on the held-out 2-GPU runs (mean error 2.2 points), suggests:
- Least-loaded collapses as clusters grow: cache reuse falls to 2% at 400 GPUs.
- Affinity's capacity per GPU stays roughly flat.
- Per-domain GPU pools beat affinity at scale only if they are sized to the actual traffic mix.

See [sim/README.md](sim/README.md).

Figures: `figures/` (measured), `figures/sim/` (simulated).

## How it works

```
load generator ──OpenAI API + X-Session-Id, X-Domain──▶ Affinity-Router (FastAPI)
                                                          │ in-flight counts, session→GPU map
                                         ┌────────────────┴────────────────┐
                                         ▼                                 ▼
                     vLLM replica, GPU 0 (A100 40GB)     vLLM replica, GPU 1 (A100 40GB)
                     Llama 3.1 8B + finance & coding LoRA, prefix caching on (both replicas)
```

Both replicas are identical for every policy, so any difference comes from routing alone. vLLM handles the KV cache, prefix caching, chunked prefill and LoRA batching inside each GPU. The router decides which GPU gets each request.

## Repository layout

```
finetune/     QLoRA training (Llama 3.1 8B, rank 8) and adapter evaluation (ConvFinQA, sentiment, HumanEval)
workload/     multi-turn session traces (ConvFinQA conversations, Python stdlib code sessions)
router/       OpenAI-compatible routing proxy and the three policies (router/policies.py)
bench/        load generator, run summaries, SLO calibration, grid driver, fake vLLM server for testing
configs/      grid, workload and fine-tuning settings (YAML)
slurm/        Slurm jobs for NYU HPC: serving, training, eval, calibration, grid (1 and 2 GPUs)
analysis/     aggregation, statistics and the measured figures (python -m analysis)
dashboard/    live demo: routing events, cache hit rate, SLO, routing table, replay of recorded runs
scripts/      cloud GPU (RunPod) launcher for the live demo
sim/          calibrated scaling simulator (C core + Python), simulated results in sim/out
figures/      measured figures; figures/sim/ simulated; figures/slides/ slide versions
docs/         report, proposal, architecture, HPC runbook, run-folder format, handover
tests/        unit tests (policies, grid, analysis, dashboard, simulator router)
artifacts/    models, adapters, traces and raw runs (git-ignored)
```

## Reproduce

**On NYU HPC** (Slurm account `csci_ga_3033_085-2026fa`; see [docs/setup-hpc.md](docs/setup-hpc.md)):
```bash
sbatch slurm/train.sbatch finance   # adapters (then: coding)
sbatch slurm/eval.sbatch           # adapter evaluation
sbatch slurm/calibrate.sbatch      # 1-GPU calibration used for the SLO
sbatch slurm/grid.sbatch 50_50     # 2-GPU grid, once per mix (10_90 30_70 50_50 70_30 90_10)
sbatch slurm/grid_1gpu.sbatch      # single-GPU baseline (mixes 50_50 70_30 90_10)
```
Each run writes one self-describing folder (format: [docs/run-format.md](docs/run-format.md)).

**Analysis and figures** (CPU only):
```bash
python -m analysis --root artifacts/runs --out artifacts/analysis
python -m sim.validate && python -m sim.scale && python -m sim.plots   # simulator, see sim/README.md
pytest
```

**Dashboard without a GPU** (fake vLLM servers), or replaying a recorded run:
```bash
python -m bench.fake_server --port 8000 --name rep0 &
python -m bench.fake_server --port 8001 --name rep1 &
python -m router.server --backends http://127.0.0.1:8000,http://127.0.0.1:8001 --port 9000 &
python -m dashboard --router http://127.0.0.1:9000 --backends http://127.0.0.1:8000,http://127.0.0.1:8001 --port 9100 --trace-dir "$AR_DATA/traces"
python -m dashboard --replay artifacts/runs/<run-folder> --speed 4 --port 9100
```
See [dashboard/README.md](dashboard/README.md). The class demo ran the same code on a rented 2-GPU cloud pod (`scripts/runpod_demo.sh`). All reported numbers come from the HPC runs.

## Data

Raw run folders (per-request logs, routing events, vLLM metrics) are not in git because of their size; they live under the git-ignored `artifacts/` folder. The simulator's inputs (`sim/data/`) and the simulated results (`sim/out/`) are committed.

## Docs

- [Proposal](docs/proposal.md)
- [Architecture](docs/architecture.md)
- [HPC setup + adapter training runbook](docs/setup-hpc.md)
- [Development plan](docs/dev-plan.md)
- [Run folder format](docs/run-format.md)
- [Handover: status, results, next steps](docs/handover.md)
- [Live demo plan](docs/demo-plan.md)
- [Tasks](docs/tasks.md)

## Key references

DistServe (OSDI '24), vLLM / PagedAttention (SOSP '23), S-LoRA and Punica (MLSys '24), SGLang (NeurIPS '24), Sarathi-Serve (OSDI '24), QLoRA (NeurIPS '23). The full list is in the report.

## AI usage

AI assistants (Anthropic's Claude) were used for parts of the code, analysis, simulator, slides and report, under our direction. See the AI Usage Statement in the report.
