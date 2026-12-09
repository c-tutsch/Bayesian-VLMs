#!/bin/bash
#SBATCH --job-name=bvlm14
#SBATCH --partition=L40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=data/generated/ada-slurm/%x-%j.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
: "${BVLM_PYTHON:?Set BVLM_PYTHON to the Python executable with vLLM installed}"
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    set -- "$@" --shard "$SLURM_ARRAY_TASK_ID"
fi

# vLLM creates model lock files in the Python temporary directory.
job_tmp=$(mktemp -d /tmp/bvlm-flight.XXXXXX)
trap 'rm -rf -- "$job_tmp"' EXIT
export TMPDIR="$job_tmp"

"$BVLM_PYTHON" -u "${BVLM_ADA_RUNNER:-benchmarks/visual/run_flight_ada.py}" "$@"
