# Affinity Router dashboard

The dashboard serves a local browser UI, subscribes to router routing events, scrapes replica
metrics, and derives rolling SLO results from the load generator's request records. Its browser
connects only to the dashboard, so it does not need cross-origin access.

## Fake-backend smoke test

Run these commands from the repository root in separate terminals:

```sh
python -m bench.fake_server --port 8000 --name rep0
python -m bench.fake_server --port 8001 --name rep1
python -m router.server \
  --backends http://127.0.0.1:8000,http://127.0.0.1:8001 --port 9000
python -m dashboard \
  --router http://127.0.0.1:9000 \
  --backends http://127.0.0.1:8000,http://127.0.0.1:8001 \
  --port 9100 --trace-dir "$AR_DATA/traces"
```

Open [http://127.0.0.1:9100](http://127.0.0.1:9100). Select a policy, mix, and configured
rate, then choose **Start** or **Switch**. The UI shows the router's live routing-event sample,
per-replica metrics, and rolling goodput and SLO attainment from `requests.jsonl`.

## Cluster use

Run the dashboard on the same compute node and in the same job as the router. Forward its port
from your local machine with:

```sh
ssh -L 9100:<node>:9100 <netid>@<login-host>
```

Keep load running during an interactive GPU job; idle GPUs may be shut down after 20 minutes.

Every service binds to `127.0.0.1` by default (`--host`); reach it through an SSH tunnel.

**Traffic controls.** Pick a policy, a mix and a load, then **Start**; **Switch** restarts the
traffic under the new settings (caches reset). Besides the grid mixes, **custom…** takes any
finance share (0–100%): the dashboard builds that trace from the sessions in the recorded traces,
so the requests are real ones and only the proportion changes. The load accepts any value up to
1.5x the highest configured rate.

**Talk to the model.** The chat panel sends your messages through the same router as the
simulated traffic (session id `chat-…`, adapter finance or coding), streams the reply, and shows
what happened to the request: which GPU the router chose and why, how many prompt tokens came from
the prefix cache vs. were computed (prefill), time to first token vs. decode time, and whether the
request met the SLO. A follow-up turn in the same conversation shows the cache reuse that affinity
routing protects. Your messages appear on the routing timeline as white rings labelled "you".
Chat is off in replay mode.
On GPUs other than the A100s, pick demo loads with `--rates`, e.g. `--rates 0.6 1.0 1.4`.

## Replay

Replay recorded grid runs without starting a router or GPU. Several folders play back to back,
with a switch marker between them, so a measured static run followed by the measured affinity
run at the same mix and load looks like the live demo, using the real A100 data:

```sh
python -m dashboard --speed 4 --replay-start 30 --port 9100 --replay \
  "$AR_DATA/runs/static_50_50_r2.4_rep0" "$AR_DATA/runs/affinity_50_50_r2.4_rep0"
```

Each folder must contain `router_events.jsonl`, `metrics.jsonl`, and `requests.jsonl`. Replay uses
the same event view and calculations as live mode; recorded times are mapped onto the wall clock
as they play, and each run stops at the end of its measured window (the drain is skipped).
`--replay-start 30` skips the warmup. At speed `N`, a configured `--window W` spans `W / N`
seconds of wall time while representing `W` seconds of run time. Controls are disabled and the
page shows a **REPLAY** badge and the recorded run's name.

## Measured results tab

The **Measured results** tab shows the HPC grid: attainment vs load per mix (95% CI, hover for
each repeat), the paired affinity − static difference with significance, the highest tested load
meeting 90% / 95%, and, for a chosen mix, per-domain attainment and requests on each GPU. It reads
`dashboard/static/results.json`; regenerate it after new runs with:

```sh
python -m dashboard.export_results --runs "$AR_DATA/runs" --out dashboard/static/results.json
```

Only recorded measurements are shown. The page opens straight on this tab at `/#results`.

Goodput is the number of completed requests meeting both SLOs divided by the rolling window
length (or elapsed time during the first window). SLO attainment is the share of completed
requests in that window meeting the SLOs. A request is good when status is `ok`, TTFT is at or
below `slo.ttft_s`, and TPOT is at or below `slo.tpot_s`; a null TPOT for a one-token reply meets
the TPOT SLO. Those values are read from `configs/grid.yaml`.

The router event stream is live-only and may drop events under load. Event counts and session
counts therefore come from the load generator's request records, not from the event stream.
