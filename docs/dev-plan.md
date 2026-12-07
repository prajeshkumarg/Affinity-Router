# Development Plan

The phases are listed in dependency order, and each has exit criteria that must be met before the results built on it can be trusted. Phases 1–4 can proceed in parallel once Phase 0 is done.

```mermaid
flowchart LR
    P0[0. Environment] --> P1[1. Adapters]
    P0 --> P2[2. Workload]
    P0 --> P3[3. Load generator<br/>+ calibration]
    P0 --> P4[4. Router]
    P2 --> P3
    P1 --> P5[5. Grid runs]
    P3 --> P5
    P4 --> P5
    P5 --> P6[6. Analysis]
    P4 --> P7[7. Dashboard]
    P6 --> P8[8. Report + demo]
    P7 --> P8
```

## Phase 0: Environment
- Build a Singularity + conda overlay with a pinned vLLM version, `peft`, `trl`, `bitsandbytes`, `datasets`, `httpx`/`aiohttp` and `pandas`.
- Download `meta-llama/Llama-3.1-8B-Instruct` once to HPC scratch, and point every tool at the local path.
- Smoke test: serve the base model with `--enable-lora` on one GPU, then send a chat request and a request naming a dummy LoRA adapter.
- Write a Slurm template that uses account `csci_ga_3033_085-2026fa`, includes the partition choice and starts two vLLM servers on one node.

**Exit:** both GPUs on a `c24m170-a100-2` node serve the base model plus a LoRA adapter, and we can reach both servers from a script on the same node.

## Phase 1: Adapters
- Prepare the finance data (Financial PhraseBank, FiQA-SA, ConvFinQA) and code-instruction data in one chat format.
- Train QLoRA (rank 8) on 1× A100 for each domain, with a fixed number of steps and no hyperparameter sweeps.
- Evaluate the base model and each adapter on its own task (finance accuracy and F1, HumanEval pass@1), with the adapter served by vLLM on the bf16 base. That's the same configuration the benchmark uses.

**Exit:** two adapter directories, plus a small score table showing each adapter beats the base model on its domain.

## Phase 2: Workload generator
- Build the session corpora: finance reports with question turns, and source files with question or edit turns.
- Write a trace generator with a fixed seed, configurable mix, number of turns and output-length cap.
- Validate offline by tokenizing traces and checking the prompt-length distributions and the shared-prefix length per turn.

**Exit:** traces for 50:50, 70:30 and 90:10 mixes, with documented length statistics.

## Phase 3: Load generator and calibration
- Write an async streaming client that replays a trace with Poisson session arrivals and records TTFT, TPOT and end-to-end latency per request.
- Write a `/metrics` scraper and GPU sampler.
- **Calibration** on one replica, hitting vLLM directly:
  - Unloaded TTFT and TPOT → set the SLO (for example, a fixed multiple of unloaded p50; decide once and record it).
  - Sweep the rate until the replica saturates → choose the ~5 rate levels for the grid, spanning both replicas' combined capacity.

**Exit:** the SLO values and rate levels are written to `configs/grid.yaml`.

## Phase 4: Router
- Build an OpenAI-compatible async proxy with streaming passthrough.
- Implement the three policies as pure functions, plus in-flight tracking and the session map.
- Write unit tests with fake backends covering each policy's choice, the hybrid's threshold behavior and session map updates.
- Measure the router's overhead: TTFT through the router vs. direct, at low load.
- Add a routing-event log and an endpoint to reset state between runs.

**Exit:** tests pass, and the router adds negligible latency compared to the SLO.

## Phase 5: Grid runs
- Write a driver that reads `configs/grid.yaml` and, for each (policy, mix, rate, repeat):
  1. resets the prefix caches and router state;
  2. warms up;
  3. runs for a fixed duration;
  4. drains;
  5. writes the run directory.
- Make it resumable: skip runs whose results already exist, because nodes can be preempted or shut down when idle.
- Do a pilot first: one repeat of the full grid at a short duration, to check the numbers look sane. Then do the full 3 repeats.

**Exit:** 6 rates × 3 mixes × 3 policies × 3 repeats = 162 runs, all with complete result files.

## Phase 6: Analysis
- Compute goodput over the steady-state window, prefix hit rate and p95/p99 TTFT.
- Plots: goodput vs. rate (one panel per mix), the crossover mix, hit rate per policy, and tail latency.
- Show variance across repeats with error bars.

**Exit:** the figures and tables for the report.

## Phase 7: Dashboard
- A live view of routing events by replica, colored by domain, alongside the running hit rate and rolling goodput.
- Demo mode: replay one trace while switching the policy or mix.

## Phase 8: Report and demo

### Goal
Answer the proposal's central question with reproducible evidence: which routing policy gives the
best SLO goodput, and at what traffic mix and rate does the winner change?

### Scope boundaries
- Keep policies, mixes, rates, model, hardware, workload, SLO, and grid config fixed.
- Add no sweep dimensions or policies, and do not run inference locally.
- Treat adapter evaluation as context, not as the routing result.
- If no crossover exists, report that rather than forcing one.

### Step 0: Pre-register the analysis
Complete this step before viewing full-grid plots:
- Primary metric: SLO attainment (fraction of requests meeting the SLO). Goodput is secondary;
  record this choice in the report's methods.
- Define the crossover as the lowest rate at which the mean `(affinity - static)` changes sign,
  per mix. Call it significant only when the combined confidence intervals exclude zero.
- Decide how to report no sign change, multiple sign changes, and overlapping confidence intervals.

### Step 1: Results readiness gate
Locate the run root on the cluster; do not run inference locally. Proceed only when:
- All 162 cells are present (3 policies × 3 mixes × 6 rates × 3 repeats).
- Every cell has config, metrics, and request logs.
- Config hashes and load-generator versions are consistent across runs.
- Failed, truncated, and rerun cells are identified; list and justify every rerun.
- For each (mix, rate, repeat), policies received the identical request sequence, verified by seed
  or request-hash comparison.

If any check fails, repair or rerun the affected cells on the cluster. Pilot data is a sanity check
only and must not support headline claims.

### Step 2: Generate and verify analysis outputs
- Run Phase 6 analysis against the completed run root, writing CSVs, figures, and the summary to a
  separate output directory.
- Freeze a manifest containing the git commit, config hash, run-root path, output path, and date.
- Review attainment and goodput by rate, mix, and policy; show per-repeat points alongside CIs
  because there are only three repeats.
- Review the affinity-versus-static crossover and combined-CI significance, plus cache-hit rate,
  TTFT p95/p99, and per-replica load.
- Spot-check several cells by hand against their raw logs.

### Step 3: Write the report
1. Research question and expected cache-affinity/load-balance trade-off.
2. Fixed setup: workload, policies, model, hardware, and SLO.
3. Method: run coverage, analysis approach, and metric definitions.
4. Main results and the crossover answer, or the absence of one.
5. Explanations from cache hits, TTFT tails, and per-replica load.
6. Limitations and conclusion.

Include the adapter evaluation as context, noting that the coding adapter did not beat the base
model on HumanEval, and discuss the cold-cache TTFT misses. State the limitations: three repeats,
one model and hardware configuration, the load-generator correction, and the pilot's unreliable
absolute goodput. Every headline claim must cite a specific table or figure.

### Step 4: Slides and demo
- Build slides from the report's figures and tables: question, setup, method, main
  result/crossover, explanation, limitations, and conclusion.
- Record the backup demo first, from a completed run on the cluster node. Label replay as "replay",
  not "live".
- Demo flow: short run, live events and metrics, policy switch, and draining status.
- Rehearse the live demo at least twice. Set a cutoff, such as one day before the presentation, to
  switch to replay if the live GPU or node is unreliable.
- Prepare a one-line fallback script for each demo step in case something stalls.

### Step 5: Final review
- Traceability: map every claim to a table or figure, with uncertainty visible.
- Reproducibility: regenerate all outputs from run folders and the fixed config with one documented
  command or target, and confirm the outputs match.
- Update `docs/handover.md` with final results, output locations, manifest, limitations,
  regeneration command, and demo instructions.

### Suggested order and checkpoints
1. Complete Step 0 and pass the blocking Step 1 gate.
2. Generate and verify analysis outputs; freeze the manifest.
3. Draft the report; record the backup demo in parallel.
4. Build slides and rehearse the demo.
5. Complete final review and update the handover.

### Exit criteria
- The reviewed report and slide deck answer the research question using the complete 162-run grid.
- Analysis can be regenerated from run folders and config with a documented command.
- The live demo is rehearsed and has a verified recorded backup.
- `docs/handover.md` is updated.

## GPU budget (300 GPU-hour allocation)

| Item | Estimate |
|---|---|
| Environment and smoke tests (prefer L4 partitions) | ~5 GPU-h |
| Adapter training + eval (1× A100) | ~15–25 GPU-h |
| Calibration | ~5 GPU-h |
| Pilot grid | ~8 GPU-h |
| Full grid (45 × 3, ~5 min each, 2 GPUs) | ~25 GPU-h |
| Reruns and dashboard demo | ~20 GPU-h |
| **Total** | **~80–90 GPU-h** |

## Risks

| Risk | Mitigation |
|---|---|
| Idle-GPU auto-shutdown (20 min) kills interactive sessions | Run the grid as batch jobs; checkpoint each run |
| vLLM metric or API names differ by version | Pin the version; check metric names during the Phase 0 smoke test |
| Cache effects are too small to see | Make sure sessions have long shared prefixes and several turns; verify the hit rate in the pilot |
| No crossover appears in the tested range | Still a result. Report it, and check whether rates reach saturation |
| QLoRA adapter served on the bf16 base loses quality | Phase 1 evaluates on the exact served configuration |
