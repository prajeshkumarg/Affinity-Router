#!/bin/bash
#SBATCH --job-name=ar-smoke
#SBATCH --account=csci_ga_3033_085-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:40:00
#SBATCH --output=logs/%x-%j.out
#
# vLLM smoke test (tasks T0.4, T0.5, T0.7): serve Llama 3.1 8B + both adapters on every GPU
# of the node, then check models, adapters, streaming TTFT and prefix-cache hits on each.
#
# Submit from the repo root:
#   1 GPU:  sbatch slurm/smoke_vllm.sbatch
#   2 GPUs: sbatch -p c24m170-a100-2 --gres=gpu:2 --cpus-per-task=16 --mem=128G slurm/smoke_vllm.sbatch 2

NGPU="${1:-1}"
source slurm/common.sh
source slurm/serve.sh
trap stop_vllm EXIT

nvidia-smi --query-gpu=index,name,memory.total --format=csv

PORTS=()
for ((i = 0; i < NGPU; i++)); do
  port=$((8000 + i))
  PORTS+=("$port")
  start_vllm "$i" "$port" "logs/vllm-${SLURM_JOB_ID}-gpu${i}.log"
done
for port in "${PORTS[@]}"; do
  wait_healthy "$port" 900 || { tail -50 "logs/vllm-${SLURM_JOB_ID}-gpu0.log"; exit 1; }
done

PORT_LIST=$(IFS=,; echo "${PORTS[*]}")
status=0
run_in_env "python -m bench.smoke_vllm --ports $PORT_LIST --out logs/smoke-${SLURM_JOB_ID}.json" || status=$?

nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv
echo "done $(date -Is) status=$status"
exit $status
