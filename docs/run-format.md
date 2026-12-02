# Run Folder Format

One benchmark run (one policy × mix × rate × repeat) = one folder written by `bench.loadgen`.
This is the interface between the load generator and the grid driver / analysis.

```
<run>/
  config.json     how the run was produced
  requests.jsonl  one line per request
  metrics.jsonl   vLLM metric snapshots, one line per replica per scrape
  summary.json    computed by bench.summary (recomputable)
```

Suggested name: `<policy>_<mix>_r<rate>_rep<k>`, e.g. `affinity_70_30_r1.6_rep0`.

## config.json

All `bench.loadgen` arguments plus:

| Field | Meaning |
|---|---|
| `trace`, `session_offset` | trace file and first session used |
| `url` | router or vLLM base URL the traffic went to |
| `rate` | offered session arrival rate (sessions/s, Poisson) |
| `warmup`, `duration_s`, `drain` | phase lengths in seconds |
| `think_mean`, `seed` | think-time mean and RNG seed |
| `labels` | free-form `--label key=value` pairs; the grid sets `policy`, `mix`, `rate`, `repeat` |
| `cache_reset` | `{url: true/false}`: whether each replica's prefix cache was reset before the run |
| `git_commit`, `started_at`, `host` | provenance |

## requests.jsonl

Times are seconds since the run started (`t_*`) or durations (`*_s`).

| Field | Meaning |
|---|---|
| `session_id`, `domain`, `model`, `turn` | which session, `finance`/`coding`, adapter name, turn index (0-based) |
| `phase` | `warmup`, `measure` or `drain`, from the send time. **Analyze `measure` only.** |
| `t_send`, `t_first`, `t_done` | request sent, first content token, last token |
| `ttft_s` | time to first token |
| `tpot_s` | (t_done − t_first) / (output_tokens − 1); `null` for 1-token replies |
| `e2e_s` | end-to-end latency |
| `prompt_tokens`, `output_tokens` | from vLLM usage |
| `cached_tokens` | prompt tokens served from the prefix cache (vLLM usage), `null` if not reported |
| `replica` | value of the `x-replica` response header (set by the router); `null` when hitting vLLM directly |
| `status` | `ok`, `error` or `timeout` (still running when the drain ended) |
| `error` | message for non-ok requests |

## metrics.jsonl

`{"t": 12.0, "replica": 0, "url": "http://127.0.0.1:8000", "values": {...}}`, every `--scrape-interval` s.
`values` is `null` if the scrape failed. Counters are cumulative; take differences over the window.

| Key | vLLM metric |
|---|---|
| `running`, `waiting` | `vllm:num_requests_running`, `vllm:num_requests_waiting` |
| `kv_cache_usage` | `vllm:kv_cache_usage_perc` (0–1) |
| `prefix_cache_hits`, `prefix_cache_queries` | `vllm:prefix_cache_hits_total`, `vllm:prefix_cache_queries_total` (tokens) |
| `prompt_tokens`, `generation_tokens` | `vllm:prompt_tokens_total`, `vllm:generation_tokens_total` |
| `preemptions` | `vllm:num_preemptions_total` |

## summary.json

From `bench.summary` (re-run any time: `python -m bench.summary <run> --slo-ttft X --slo-tpot Y --write`):

- `achieved_request_rate`, `completed_request_rate`: measure-phase requests sent / completed per second
- `all`, `by_domain.<d>`: counts, TTFT/TPOT/E2E percentiles, `cache_hit_rate` = cached / prompt tokens
- `by_replica`: request count per replica
- with an SLO: `goodput_rps` = measure-phase requests that are `ok` **and** meet both SLOs, per second of the window; `slo_attainment` = their share of measure-phase requests

## Testing without a GPU

`python -m bench.fake_server --port 8000 --name rep0` serves the same API (streaming, usage with
`cached_tokens`, `/metrics`, `/reset_prefix_cache`) with load-dependent latency, so the grid driver
and analysis can be built and tested end to end on any machine.
