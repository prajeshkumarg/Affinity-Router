#!/bin/bash
#SBATCH --job-name=ar-eval
#SBATCH --account=csci_ga_3033_085-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
#
# Adapter eval (T1.6-T1.7): base vs. finance vs. coding on sentiment, ConvFinQA and HumanEval,
# served by the same vLLM setup as the experiment.
# Submit from the repo root:  sbatch slurm/eval.sbatch
# Results: artifacts/eval/<timestamp>/table.md

source slurm/common.sh
source slurm/serve.sh
trap stop_vllm EXIT

start_vllm 0 8000 "logs/vllm-${SLURM_JOB_ID}-gpu0.log"
wait_healthy 8000 900 || { tail -50 "logs/vllm-${SLURM_JOB_ID}-gpu0.log"; exit 1; }

status=0
run_in_env "python -m finetune.eval_adapters --port 8000" || status=$?
echo "done $(date -Is) status=$status"
exit $status
