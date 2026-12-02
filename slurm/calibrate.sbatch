#!/bin/bash
#SBATCH --job-name=ar-calibrate
#SBATCH --account=csci_ga_3033_085-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=01:15:00
#SBATCH --output=logs/%x-%j.out
#
# Calibration (T3.5-T3.6) on one replica, no router: baseline latency -> SLO, rate sweep ->
# single-replica capacity -> grid rate levels.
# Needs traces: python -m workload.build_traces (see docs/setup-hpc.md).
# Submit from the repo root:  sbatch slurm/calibrate.sbatch
# Results: artifacts/calibration/<timestamp>/{calibration.json, grid.yaml}

source slurm/common.sh
source slurm/serve.sh
trap stop_vllm EXIT

start_vllm 0 8000 "logs/vllm-${SLURM_JOB_ID}-gpu0.log"
wait_healthy 8000 900 || { tail -50 "logs/vllm-${SLURM_JOB_ID}-gpu0.log"; exit 1; }

nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used --format=csv -l 5 \
  >"logs/gpu-${SLURM_JOB_ID}.csv" &
GPU_SAMPLER=$!

status=0
run_in_env "python -m bench.calibrate --url http://127.0.0.1:8000" || status=$?
kill "$GPU_SAMPLER" 2>/dev/null || true
echo "done $(date -Is) status=$status"
exit $status
