#!/bin/bash
#SBATCH --job-name=ar-pilot
#SBATCH --account=csci_ga_3033_085-2026fa
#SBATCH --partition=c24m170-a100-2
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x-%j.out
#
# Router pilot on 2x A100: two vLLM replicas + the Affinity Router, then every policy x mix at
# a couple of rates with short runs (bench.pilot). ~50 min for the default 2 rates.
# Submit from the repo root:  sbatch slurm/router_pilot.sbatch
#   other rates:              sbatch slurm/router_pilot.sbatch "1.2 2.0"
# Results: artifacts/pilot/<timestamp>/pilot.md (+ one run folder per run)

RATES="${1:-1.6 2.4}"
source slurm/common.sh
source slurm/serve.sh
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

status=0
run_in_env "python -m bench.pilot --rates $RATES" || status=$?
kill "$GPU_SAMPLER" 2>/dev/null || true
echo "done $(date -Is) status=$status"
exit $status
