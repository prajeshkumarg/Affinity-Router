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

## Replay

Replay a completed run folder without starting a router or GPU:

```sh
python -m dashboard --replay "$AR_DATA/runs/<run-folder>" --speed 4 --port 9100
```

The folder must contain `router_events.jsonl`, `metrics.jsonl`, and `requests.jsonl`. Replay uses
the same event view and calculations as live mode. At speed `N`, a configured `--window W` spans
`W / N` seconds of wall time while representing `W` seconds of run time. Controls are disabled
and the page shows a **REPLAY** badge.

Goodput is the number of completed requests meeting both SLOs divided by the rolling window
length (or elapsed time during the first window). SLO attainment is the share of completed
requests in that window meeting the SLOs. A request is good when status is `ok`, TTFT is at or
below `slo.ttft_s`, and TPOT is at or below `slo.tpot_s`; a null TPOT for a one-token reply meets
the TPOT SLO. Those values are read from `configs/grid.yaml`.

The router event stream is live-only and may drop events under load. Event counts and session
counts therefore come from the load generator's request records, not from the event stream.
