#!/bin/bash
#SBATCH --job-name=ar-grid
#SBATCH --account=csci_ga_3033_085-2026fa
#SBATCH --partition=c24m170-a100-2
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
#
# Full grid for one mix. Submit one job per mix:
#   sbatch slurm/grid.sbatch 50_50
#   sbatch slurm/grid.sbatch 70_30
#   sbatch slurm/grid.sbatch 90_10
# Optional arguments: mix repeats warmup_s duration_s drain_s run_root kind extra_grid_args
# Pilot example:
#   sbatch slurm/grid.sbatch 50_50 1 30 90 60 "$AR_DATA/pilot-grid" pilot
# Extra rates for one mix (results go to the default run root):
#   sbatch slurm/grid.sbatch 70_30 3 30 240 60 "" grid "--rates 4.0 4.8"
# Theta sweep (separate run root, so the theta=4 runs are never overwritten):
#   sbatch slurm/grid.sbatch 50_50 3 30 240 60 "$PWD/artifacts/runs_theta8" grid \
#     "--grid configs/grid_theta8.yaml --policies affinity --rates 1.6 2.4 3.2"

MIX="${1:-50_50}"
REPEATS="${2:-3}"
WARMUP="${3:-30}"
DURATION="${4:-240}"
DRAIN="${5:-60}"
RUN_ROOT="${6:-}"
KIND="${7:-grid}"
EXTRA="${8:-}"

if [[ ! "$MIX" =~ ^[0-9]{2}_[0-9]{2}$ ]]; then
  echo "ERROR: mix must look like 70_30, got '$MIX'" >&2
  exit 2
fi

source slurm/common.sh
source slurm/serve.sh

if [[ ! -s "$AR_DATA/traces/mix_${MIX}.jsonl" ]]; then
  echo "ERROR: trace $AR_DATA/traces/mix_${MIX}.jsonl missing; run workload.build_traces first" >&2
  exit 2
fi
trap stop_vllm EXIT

start_vllm 0 8000 "logs/vllm-${SLURM_JOB_ID}-gpu0.log"
start_vllm 1 8001 "logs/vllm-${SLURM_JOB_ID}-gpu1.log"
for port in 8000 8001; do
  wait_healthy "$port" 900 || { tail -50 "logs/vllm-${SLURM_JOB_ID}-gpu0.log"; exit 1; }
done
start_router affinity 9000 "http://127.0.0.1:8000,http://127.0.0.1:8001" \
  "logs/router-${SLURM_JOB_ID}.log"
wait_healthy 9000 120 || { tail -50 "logs/router-${SLURM_JOB_ID}.log"; exit 1; }

nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 5 \
  >"logs/gpu-${SLURM_JOB_ID}.csv" &
GPU_SAMPLER=$!
cleanup_sampler() {
  kill "$GPU_SAMPLER" 2>/dev/null || true
}
trap 'cleanup_sampler; stop_vllm' EXIT

GRID_ARGS="--mixes $MIX --repeats $REPEATS --warmup $WARMUP --duration $DURATION --drain $DRAIN --kind $KIND"
if [[ -n "$RUN_ROOT" ]]; then
  GRID_ARGS="$GRID_ARGS --run-root $RUN_ROOT"
fi
if [[ -n "$EXTRA" ]]; then
  GRID_ARGS="$GRID_ARGS $EXTRA"
fi
echo "grid args: $GRID_ARGS"

status=0
run_in_env "python -m bench.grid $GRID_ARGS" || status=$?
echo "done $(date -Is) status=$status"
exit "$status"
