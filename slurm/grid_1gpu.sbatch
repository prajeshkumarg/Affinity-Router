#!/bin/bash
#SBATCH --job-name=ar-grid-1gpu
#SBATCH --account=csci_ga_3033_085-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
#
# Single-GPU baseline: ONE vLLM replica on one A100 serving both LoRA adapters (finance and
# coding), behind the same router, load generator and metrics as the 2-GPU grid. With a single
# backend every policy sends everything to replica 0, so the runs use least_loaded and are
# written to their own run root (never mixed with the 2-GPU runs).
#
#   sbatch slurm/grid_1gpu.sbatch                      # 50_50 70_30 90_10, default rates
#   sbatch slurm/grid_1gpu.sbatch "70_30" "0.4 0.8"    # subset of mixes / rates
#
# Default loads are half the 2-GPU loads, so 1 GPU at r compares with 2 GPUs at 2r.

MIXES="${1:-50_50 70_30 90_10}"
RATES="${2:-0.4 0.6 0.8 1.0 1.2 1.6}"
REPEATS="${3:-3}"
RUN_ROOT="${4:-$PWD/artifacts/runs_1gpu}"

source slurm/common.sh
source slurm/serve.sh
for mix in $MIXES; do
  if [[ ! -s "$AR_DATA/traces/mix_${mix}.jsonl" ]]; then
    echo "ERROR: trace $AR_DATA/traces/mix_${mix}.jsonl missing" >&2
    exit 2
  fi
done
trap stop_vllm EXIT

start_vllm 0 8000 "logs/vllm-${SLURM_JOB_ID}-gpu0.log"
wait_healthy 8000 900 || { tail -50 "logs/vllm-${SLURM_JOB_ID}-gpu0.log"; exit 1; }
start_router least_loaded 9000 "http://127.0.0.1:8000" "logs/router-${SLURM_JOB_ID}.log"
wait_healthy 9000 120 || { tail -50 "logs/router-${SLURM_JOB_ID}.log"; exit 1; }

nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 5 \
  >"logs/gpu-${SLURM_JOB_ID}.csv" &
GPU_SAMPLER=$!
trap 'kill "$GPU_SAMPLER" 2>/dev/null || true; stop_vllm' EXIT

GRID_ARGS="--backends http://127.0.0.1:8000 --policies least_loaded --mixes $MIXES --rates $RATES"
GRID_ARGS="$GRID_ARGS --repeats $REPEATS --warmup 30 --duration 240 --drain 60 --run-root $RUN_ROOT"
echo "grid args: $GRID_ARGS"

status=0
run_in_env "python -m bench.grid $GRID_ARGS" || status=$?
echo "done $(date -Is) status=$status"
exit "$status"
