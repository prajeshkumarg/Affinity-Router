# Scaling simulator: does affinity routing still win at 400 GPUs?

We measured 1 and 2 GPUs. This folder extends the study to clusters of up to 400 GPUs with a
discrete-event simulator. The simulator is **calibrated only on the measured 1-GPU runs** and
**checked against the held-out 2-GPU runs** before it is used beyond 2 GPUs. Anything below that
says "simulated" is a model result, not a measurement. Keep the two apart in the report.

## How it works

| Piece | What it models | Where it comes from |
|---|---|---|
| Traffic | Poisson session arrivals, closed-loop turns with exponential think time (mean 1 s), 30 s warm-up / 240 s measured / 60 s drain, same SLO (TTFT ≤ 0.3 s, TPOT ≤ 47.1 ms) | identical to `bench/loadgen.py` and `configs/grid.yaml` |
| Sessions | per turn: prompt tokens, output tokens, and cached tokens when the previous turn ran on the same GPU | `sim/data/catalog.csv`, built from every measured request (`sim.catalog`) |
| Router | static, least-loaded, affinity (θ = 4) | same decision rules as `router/policies.py`; `tests/test_sim_router.py` checks the C router makes identical decisions |
| GPU | vLLM-style continuous batching: each step runs decodes first, then prefill chunks, up to 2048 tokens; step time = c0 + c_tok·tokens + c_ctx·decode context | fitted to the 1-GPU runs (`sim.calibrate`) |
| KV cache | 168k tokens per replica, shared by running requests and an LRU prefix cache of finished turns | measured from vLLM's `kv_cache_usage` on the 1-GPU runs (`sim.kv_capacity`, IQR 166k to 170k) |

Fitted model (`sim/data/gpu_model.json`): c0 = 14.6 ms per step, c_tok = 77 µs per token,
c_ctx = 0.15 ms per 1000 decode-context tokens, 36 ms fixed per-request overhead (HTTP, router,
tokenisation). A 2048-token step budget fit slightly better than 4096 or 8192 (as far as we know it is
also vLLM's default for a 40 GB GPU; we did not set it).

The core loop is C (`engine.c`), called from Python (`engine.py`). A 400-GPU run (~300k requests)
takes about 1 s.

## Validation on the held-out 2-GPU runs

![validation](../figures/sim/validation.png)

- 102 cells (3 policies × 5 mixes × 6 to 8 loads), none used in fitting.
- SLO attainment error: mean 2.2 points, median 1.2 points; 88% of cells within 5 points.
- Cache reuse error: mean 1.7 points.
- Same best policy in 17 of 18 cells where the measured winner is clear (> 2 points). The miss
  (70:30 at 4.8 sessions/s) is a cell where every policy is far below the SLO.
- Capacity at 90%: affinity matches the measurement at 4 of 5 mixes (70:30: 2.4 vs 3.2 sessions/s).
- **Known bias:** the simulator is pessimistic for a GPU that serves only finance traffic (static at
  90:10: 2.4 simulated vs 4.0 measured), and optimistic for static's single coding GPU at 10:90
  (0.8 vs 0.4). The pool-based results below lean on the first case, so they probably
  understate the domain-pool advantage at finance-heavy mixes.

## Scaling results (simulated)

Policies at N GPUs:

- **Least-loaded** and **affinity (θ = 4)**: the measured rules, over all N replicas.
- **Affinity, two random choices**: compares the chat's GPU with one random other GPU instead of
  scanning all N. This is what a router would do if scanning every replica is too slow.
- **Domain pools**: finance and coding get separate GPU pools, with the affinity rule inside each
  pool. At N = 2 this is exactly the measured static split. *Even split*: half the GPUs each, which is
  what a plan made for 50:50 traffic gives. *Sized to the mix*: pool sizes follow each domain's GPU
  demand, an oracle that knows the traffic mix in advance.

Capacity per GPU = highest offered load (new sessions/s per GPU) with ≥ 90% SLO attainment.

![capacity](../figures/sim/scale_capacity.png)

| Mix | GPUs | Affinity | Two random choices | Least-loaded | Pools, even | Pools, sized |
|---|---|---|---|---|---|---|
| 10:90 | 2 | 0.7 | 0.7 | 0.2 | 0.4 | 0.4 |
| | 400 | 0.5 | 0.6 | < 0.2 | 0.3 | 0.6 |
| 50:50 | 2 | 1.1 | 1.1 | 0.6 | 0.9 | 0.9 |
| | 400 | 0.9 | 1.0 | < 0.2 | 0.7 | 1.1 |
| 70:30 | 2 | 1.4 | 1.5 | 0.7 | 1.4 | 1.4 |
| | 400 | 1.5 | 1.4 | < 0.2 | 1.6 | 2.0 |
| 90:10 | 2 | 2.3 | 2.3 | 1.4 | 1.6 | 1.6 |
| | 400 | 2.7 | 2.5 | 0.8 | 2.7 | ≥ 3.0 (scan limit) |

Full table: `sim/out/scale_capacity.csv`; every simulated cell: `sim/out/scale.csv`.

![cache](../figures/sim/scale_cache.png)

What the simulation shows:

1. **Least-loaded gets worse as the cluster grows.** A follow-up turn lands on the GPU that holds its
   history about 1/N of the time. Cache reuse falls from 0.57 at 2 GPUs to 0.02 at 400, 99.7% of
   follow-ups land on a new GPU, and capacity drops below 0.2 sessions/s per GPU at every mix except
   90:10. Affinity's advantage over least-loaded therefore **grows** with scale.
2. **Affinity scales.** Its capacity per GPU stays within about 0.2 sessions/s of its 2-GPU value
   from 2 to 400 GPUs, cache reuse stays at ~0.76, and at most 2% of follow-ups move. The cheap
   two-random-choices version is within 0.2 sessions/s per GPU of the full scan (0.1 better at
   coding-heavy mixes, 0.2 worse at 90:10).
3. **The winner can flip at scale, but only for a correctly sized split.** With many GPUs, separate
   domain pools sized to the actual mix match or slightly beat affinity at coding-heavy mixes and beat
   it clearly at 50:50 and above (70:30: 2.0 vs 1.5). The reason is interference: on a shared GPU, short finance requests
   share steps with 2048-token coding prefill chunks, which delays their first token and stretches
   their few decode steps. The measured 2-GPU runs show the same effect. At 50:50 and 2.0
   sessions/s, 5.3% of finance requests miss the TPOT target under affinity vs 0.6% under static.
   At 2 GPUs the pools can't be sized (one GPU each), so that cost dominates and affinity wins.
4. **An even split is the risky choice.** Pools sized for 50:50 fall behind affinity whenever the
   traffic is coding-heavy (10:90: 0.3 vs 0.5 per GPU at 400 GPUs). Affinity needs no knowledge of
   the mix.

In one line: at scale, sharing GPUs with affinity routing is the safe default, least-loaded is ruled
out, and splitting GPUs by domain only pays off if the split tracks the traffic mix. That points to a
hybrid, domain pools with affinity inside and pool sizes adapted to the observed mix, as future work.

## Limits

- One model size (8B) and the 1-GPU cost model, replicated N times. Network, router CPU and
  multiple router instances are not modelled. The router is assumed to see exact in-flight counts.
- Sessions above 2 GPUs are resampled from the measured traces. No new prompts are generated.
- The prefix cache keeps one entry per session per GPU and evicts whole entries (vLLM evicts blocks).
- θ stays at 4 for all N. Pool sizes are rounded, so small clusters (4 GPUs) can be mis-sized.
- Load scan: 0.2 to 3.0 sessions/s per GPU in 0.1 steps; 2 seeds up to 16 GPUs, 1 seed above
  (each large run has 10⁵ or more requests).

## Reproduce

```bash
# from raw runs (artifacts/ is git-ignored; outputs in sim/data are committed)
python -m sim.catalog  artifacts/runs artifacts/runs_1gpu --out sim/data/catalog.csv
python -m sim.measured artifacts/runs artifacts/runs_1gpu --out sim/data/measured.csv
python -m sim.kv_capacity artifacts/runs_1gpu      # -> 168k tokens, set in sim/calibrate.py
python -m sim.calibrate --budgets 2048             # ~15 min on one core
# from the committed sim/data files
python -m sim.validate                             # sim/out/validation*.csv
python -m sim.scale                                # sim/out/scale.csv (~30 min on 2 cores, split with --n)
python -m sim.scale --fixed-load                   # sim/out/scale_fixed.csv
python -m sim.plots                                # figures/sim/*.png
pytest tests/test_sim_router.py
```

Runs on CPU only (needs gcc, numpy, pandas, scipy, matplotlib). It never touches a GPU or a model.
