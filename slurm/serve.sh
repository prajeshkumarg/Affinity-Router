# vLLM replica helpers. Source after slurm/common.sh. Used by the smoke test and the grid runs.
#
#   start_vllm <gpu_index> <port> <log_file>   # launches one replica in the background
#   wait_healthy <port> [timeout_s]            # blocks until /health answers
#   start_router <policy> <port> <backends> <log> # launches the Affinity Router
#   stop_vllm                                  # kills every replica/router started here
#
# Every replica is identical: base model in bf16, both LoRA adapters registered,
# prefix caching on, everything else at vLLM defaults (see docs/proposal.md, "Held fixed").

export AR_MAX_MODEL_LEN="${AR_MAX_MODEL_LEN:-8192}"   # sessions are ~2-6k tokens
export VLLM_CACHE_ROOT="$AR_DATA/vllm_cache"           # keep compile caches off $HOME
export TRITON_CACHE_DIR="$AR_DATA/triton_cache"
export HF_HUB_OFFLINE=1
export VLLM_SERVER_DEV_MODE=1   # enables POST /reset_prefix_cache (localhost only)
mkdir -p "$VLLM_CACHE_ROOT" "$TRITON_CACHE_DIR"

VLLM_PIDS=()

start_vllm() {
  local gpu="$1" port="$2" log="$3"
  CUDA_VISIBLE_DEVICES="$gpu" singularity exec --nv \
    --overlay "$OVERLAY":ro --bind "$AR_DATA" "$SIF" /bin/bash -c "
      source /ext3/env.sh && cd $AR_REPO && exec vllm serve $AR_MODEL_DIR \
        --served-model-name base \
        --host 127.0.0.1 --port $port \
        --dtype bfloat16 \
        --generation-config vllm \
        --max-model-len $AR_MAX_MODEL_LEN \
        --enable-prefix-caching \
        --enable-prompt-tokens-details \
        --enable-lora --max-loras 2 --max-lora-rank 8 \
        --lora-modules finance=$AR_ADAPTERS_DIR/finance/current coding=$AR_ADAPTERS_DIR/coding/current
    " >"$log" 2>&1 &
  VLLM_PIDS+=("$!")
  echo "started vLLM on GPU $gpu, port $port (pid $!), log $log"
}

wait_healthy() {
  local port="$1" timeout="${2:-900}" waited=0
  until curl -sf "http://127.0.0.1:$port/health" >/dev/null; do
    sleep 5
    waited=$((waited + 5))
    if ((waited >= timeout)); then
      echo "ERROR: port $port not healthy after ${timeout}s" >&2
      return 1
    fi
  done
  echo "port $port healthy after ${waited}s"
}

# start_router <policy> <port> <backend_urls_csv> <log_file>   (cleaned up by stop_vllm)
start_router() {
  local policy="$1" port="$2" backends="$3" log="$4"
  singularity exec --overlay "$OVERLAY":ro --bind "$AR_DATA" "$SIF" /bin/bash -c "
      source /ext3/env.sh && cd $AR_REPO && exec python -m router.server \
        --backends $backends --policy $policy --port $port
    " >"$log" 2>&1 &
  VLLM_PIDS+=("$!")
  echo "started router ($policy) on port $port -> $backends (pid $!), log $log"
}

stop_vllm() {
  for pid in "${VLLM_PIDS[@]:-}"; do
    [[ -n "$pid" ]] && kill "$pid" 2>/dev/null || true
  done
  wait 2>/dev/null || true
}
