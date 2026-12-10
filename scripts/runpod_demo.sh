#!/usr/bin/env bash
# Affinity-Router live demo on a RunPod pod with 2 GPUs.
#
#   bash runpod_demo.sh          # set up (first run only) and start everything
#   bash runpod_demo.sh stop     # stop the services started here
#   bash runpod_demo.sh status   # health of each service
#
# Brings up the same serving setup as slurm/serve.sh, without Singularity:
#   vLLM :8000 on GPU 0, vLLM :8001 on GPU 1   (Llama 3.1 8B Instruct bf16, finance + coding LoRA,
#                                               prefix caching on, max length 8192)
#   router :9000   ->  both replicas
#   dashboard :9100
# Every service binds to 127.0.0.1; reach the dashboard through an SSH tunnel to port 9100.
#
# Everything lives under /workspace (the pod's volume disk), so after a pod stop/start a rerun
# skips the install, the model download and most of vLLM's compile.
#
# Needs, on the pod:
#   HF_TOKEN            in the environment (only for the first run, to download the gated model)
#   /workspace/handover.tgz   the handover bundle (adapters + traces; see docs/handover.md section 4),
#                             copied up with scp. Only needed until it has been unpacked once.
set -euo pipefail

WS="${WS:-/workspace}"
REPO_URL="${REPO_URL:-https://github.com/prajeshkumarg/Affinity-Router.git}"
BRANCH="${BRANCH:-demo}"            # the live dashboard (chat, results tab, --host) is on demo
HANDOVER="${HANDOVER:-$WS/handover.tgz}"
VENV="${VENV:-$WS/venv}"
LOGS="$WS/demo_logs"
PIDS="$LOGS/pids"
POLICY="${POLICY:-affinity}"          # router's starting policy; the dashboard switches it live

# Ports, as in dashboard/README.md and router/server.py defaults.
VLLM_PORTS=(8000 8001)
ROUTER_PORT=9000
DASH_PORT=9100

export AR_REPO="$WS/Affinity-Router"
mkdir -p "$LOGS"

log() { echo "[$(date +%H:%M:%S)] $*"; }

stop_all() {
  if [[ -f "$PIDS" ]]; then
    while read -r pid name; do
      # The pid file outlives a pod stop/start, so check the pid is still one of ours.
      if ps -p "$pid" -o args= 2>/dev/null | grep -qE 'vllm serve|router\.server|-m dashboard'; then
        kill -- "-$pid" 2>/dev/null || kill "$pid" 2>/dev/null || true
        log "stopped $name (pid $pid)"
      fi
    done <"$PIDS"
    rm -f "$PIDS"
  else
    log "nothing recorded in $PIDS"
  fi
}

status_all() {
  for p in "${VLLM_PORTS[@]}"; do
    curl -sf "http://127.0.0.1:$p/health" >/dev/null && echo "vLLM :$p     up" || echo "vLLM :$p     DOWN"
  done
  # /router/events is an SSE stream: a timeout (28) after connecting means the router is up
  local rc=0
  curl -sf -o /dev/null --max-time 2 "http://127.0.0.1:$ROUTER_PORT/router/events" || rc=$?
  [[ $rc == 0 || $rc == 28 ]] && echo "router :$ROUTER_PORT  up" || echo "router :$ROUTER_PORT  DOWN"
  curl -sf -o /dev/null "http://127.0.0.1:$DASH_PORT/" && echo "dashboard :$DASH_PORT up" ||
    echo "dashboard :$DASH_PORT DOWN"
}

case "${1:-start}" in
  stop) stop_all; exit 0 ;;
  status) status_all; exit 0 ;;
  start) ;;
  *) echo "usage: $0 [start|stop|status]" >&2; exit 2 ;;
esac

# ---- checks -----------------------------------------------------------------------------------
ngpu=$(nvidia-smi -L | wc -l)
if ((ngpu < 2)); then
  echo "ERROR: need 2 GPUs, nvidia-smi sees $ngpu" >&2
  exit 1
fi
nvidia-smi -L

if [[ -f "$PIDS" ]]; then
  log "services from an earlier start are recorded; stopping them first"
  stop_all
fi

# The runpod/pytorch image runs nginx as a proxy for its VS Code / Jupyter ports, and one of
# its listeners is 8001, which the GPU 1 replica needs. The demo uses none of those proxies.
if ss -ltnp 2>/dev/null | grep -E ":(8000|8001|$ROUTER_PORT|$DASH_PORT)\s" | grep -q nginx; then
  log "the image's nginx holds a demo port; stopping nginx"
  nginx -s stop 2>/dev/null || pkill -x nginx || true
  sleep 1
fi

# ---- 1. repo ----------------------------------------------------------------------------------
if [[ -d "$AR_REPO/.git" ]]; then
  log "updating repo in $AR_REPO"
  git -C "$AR_REPO" fetch -q origin "$BRANCH"
  git -C "$AR_REPO" checkout -q "$BRANCH"
  git -C "$AR_REPO" pull -q --ff-only origin "$BRANCH"
else
  log "cloning $REPO_URL"
  git clone -q -b "$BRANCH" "$REPO_URL" "$AR_REPO"
fi
cd "$AR_REPO"
# shellcheck disable=SC1091
source env/paths.sh   # AR_DATA, HF_HOME, AR_MODEL_ID, AR_MODEL_DIR, AR_ADAPTERS_DIR
mkdir -p "$AR_DATA" "$HF_HOME"
export PYTHONPATH="$AR_REPO:${PYTHONPATH:-}"

# ---- 2. Python env (same pins as the HPC env: vLLM 0.34.0, torch 2.14.0+cu130) ----------------
# The lock was resolved on Python 3.13 (HPC Miniforge); on 3.12 its pins conflict
# (mistral-common needs numpy<2.4 there). uv fetches a standalone 3.13, kept under /workspace
# so the venv still works after a pod stop/start.
PY_VERSION="${PY_VERSION:-3.13}"
export UV_PYTHON_INSTALL_DIR="$WS/uv-python"
export UV_LINK_MODE=copy           # uv cache (container disk) and venv (/workspace) differ
if [[ ! -f "$VENV/.installed" ]]; then
  log "creating Python $PY_VERSION venv in $VENV and installing env/requirements.lock.txt"
  command -v uv >/dev/null || python3 -m pip install -q uv 2>/dev/null ||
    python3 -m pip install -q --break-system-packages uv
  rm -rf "$VENV"
  uv venv -q --python "$PY_VERSION" "$VENV"
  uv pip install -q --python "$VENV/bin/python" -r env/requirements.lock.txt
  touch "$VENV/.installed"
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"
python -c "import torch, vllm; print('torch', torch.__version__, '| vllm', vllm.__version__, \
'| cuda ok', torch.cuda.is_available())"

# ---- 3. adapters + traces from the handover bundle -------------------------------------------
if [[ ! -f "$AR_ADAPTERS_DIR/finance/finance-r8-s750/adapter_config.json" ||
      ! -f "$AR_DATA/traces/mix_50_50.jsonl" ]]; then
  if [[ ! -f "$HANDOVER" ]]; then
    echo "ERROR: adapters/traces missing and $HANDOVER not found. Copy handover.tgz there first." >&2
    exit 1
  fi
  log "unpacking $HANDOVER into $AR_DATA"
  # --no-same-owner: as root, tar would chown to the HPC uid, which /workspace's FS refuses
  tar xzf "$HANDOVER" --no-same-owner -C "$AR_DATA"
fi
ln -sfn finance-r8-s750 "$AR_ADAPTERS_DIR/finance/current"
ln -sfn coding-r8-s750 "$AR_ADAPTERS_DIR/coding/current"

# ---- 4. base model ---------------------------------------------------------------------------
if [[ ! -f "$AR_MODEL_DIR/config.json" ]]; then
  # Pod env vars (the RunPod secret) reach PID 1; a non-interactive SSH command may not see them.
  if [[ -z "${HF_TOKEN:-}" && -r /proc/1/environ ]]; then
    HF_TOKEN="$(tr '\0' '\n' </proc/1/environ | sed -n 's/^HF_TOKEN=//p')"
    export HF_TOKEN
  fi
  if [[ -z "${HF_TOKEN:-}" ]]; then
    echo "ERROR: HF_TOKEN is not set and $AR_MODEL_DIR has no model yet." >&2
    exit 1
  fi
  log "downloading $AR_MODEL_ID to $AR_MODEL_DIR (~16 GB)"
  python -m finetune.download --skip-datasets
fi

# ---- 5. vLLM replicas (flags as in slurm/serve.sh) -------------------------------------------
export AR_MAX_MODEL_LEN="${AR_MAX_MODEL_LEN:-8192}"
export VLLM_CACHE_ROOT="$AR_DATA/vllm_cache"
export TRITON_CACHE_DIR="$AR_DATA/triton_cache"
# Other JIT/compile caches default to ~/.cache and /tmp, which a pod stop wipes; keep them on
# /workspace so a restart reuses them (the restart after the first stop took 580 s without this).
export XDG_CACHE_HOME="$WS/cache"
export TORCHINDUCTOR_CACHE_DIR="$WS/cache/torchinductor"
export HF_HUB_OFFLINE=1
export VLLM_SERVER_DEV_MODE=1   # enables POST /reset_prefix_cache, used by the dashboard's Switch
mkdir -p "$VLLM_CACHE_ROOT" "$TRITON_CACHE_DIR" "$XDG_CACHE_HOME" "$TORCHINDUCTOR_CACHE_DIR"

# launch <name> <log> <cmd...>: own process group, survives the SSH session ending
launch() {
  local name="$1" logf="$2"
  shift 2
  setsid nohup "$@" >"$logf" 2>&1 </dev/null &
  echo "$! $name" >>"$PIDS"
  log "started $name (pid $!), log $logf"
}

for gpu in 0 1; do
  port="${VLLM_PORTS[$gpu]}"
  launch "vllm-gpu$gpu" "$LOGS/vllm_$port.log" env CUDA_VISIBLE_DEVICES="$gpu" \
    vllm serve "$AR_MODEL_DIR" \
      --served-model-name base \
      --host 127.0.0.1 --port "$port" \
      --dtype bfloat16 \
      --generation-config vllm \
      --max-model-len "$AR_MAX_MODEL_LEN" \
      --enable-prefix-caching \
      --enable-prompt-tokens-details \
      --enable-lora --max-loras 2 --max-lora-rank 8 \
      --lora-modules "finance=$AR_ADAPTERS_DIR/finance/current" \
                     "coding=$AR_ADAPTERS_DIR/coding/current"
done

wait_healthy() {
  local port="$1" timeout="${2:-900}" waited=0
  until curl -sf "http://127.0.0.1:$port/health" >/dev/null; do
    sleep 5
    waited=$((waited + 5))
    if ((waited >= timeout)); then
      echo "ERROR: vLLM on :$port not healthy after ${timeout}s; see $LOGS/vllm_$port.log" >&2
      tail -20 "$LOGS/vllm_$port.log" >&2
      return 1
    fi
  done
  log "vLLM :$port healthy after ${waited}s"
}
log "waiting for both replicas (first start ~5 min while vLLM compiles)"
for port in "${VLLM_PORTS[@]}"; do wait_healthy "$port"; done

BACKENDS="http://127.0.0.1:${VLLM_PORTS[0]},http://127.0.0.1:${VLLM_PORTS[1]}"

# ---- 6. router + dashboard -------------------------------------------------------------------
launch router "$LOGS/router.log" \
  python -m router.server --backends "$BACKENDS" --policy "$POLICY" \
    --host 127.0.0.1 --port "$ROUTER_PORT"
sleep 3

launch dashboard "$LOGS/dashboard.log" \
  python -m dashboard --router "http://127.0.0.1:$ROUTER_PORT" --backends "$BACKENDS" \
    --host 127.0.0.1 --port "$DASH_PORT" --trace-dir "$AR_DATA/traces"
for _ in $(seq 30); do   # the dashboard can take several seconds to bind
  curl -sf -o /dev/null "http://127.0.0.1:$DASH_PORT/" && break
  sleep 1
done

status_all
cat <<EOF

Demo is up. On your laptop, open the SSH tunnel to port $DASH_PORT and browse to
  http://127.0.0.1:$DASH_PORT
Logs: $LOGS     Stop the services: bash $0 stop
Keep traffic running: RunPod bills the pod by the hour whether or not it is in use.
EOF
