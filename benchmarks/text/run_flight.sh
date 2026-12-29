#!/bin/bash
#SBATCH --job-name=flight
#SBATCH --partition=L40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=slurm_logs/%j-%x.out
#SBATCH --error=slurm_logs/%j-%x.err
# Usually started by launch.py, which adds --gres/--time etc. from the config's slurm: section:
#   python launch.py configs/qwen3.5-9b.yaml   ->   runs/<date>_qwen3.5-9b/
# Direct use: mkdir -p slurm_logs && sbatch [--gres=gpu:2 ...] run_flight.sh --config configs/x.yaml
# The #SBATCH lines below are defaults; sbatch options on the command line override them.
# When the job ends (also on failure or time limit) the SLURM logs are copied into the run folder:
# slurm.out (committed) and slurm.err (progress bars, gitignored).
set -euo pipefail
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate "${BENCH_ENV:-bayes-bench}"  # BENCH_ENV=<env> python launch.py ... for a model that needs another vLLM
cd "$SLURM_SUBMIT_DIR"

# Triton compiles GPU kernels at startup. With the default cache in the shared home directory, the two
# tensor-parallel workers race on the same files (FileNotFoundError ...cubin), so each job gets a node-local cache.
export TRITON_CACHE_DIR="/tmp/triton-${USER}-${SLURM_JOB_ID}"

export RUN_DIR_FILE="slurm_logs/${SLURM_JOB_ID}.run_dir"  # run_flight.py writes its run folder here
copy_logs() {
  [ -s "$RUN_DIR_FILE" ] || return 0
  local dir
  dir=$(cat "$RUN_DIR_FILE")
  cp slurm_logs/"${SLURM_JOB_ID}"-*.out "$dir/slurm.out" 2>/dev/null || true
  cp slurm_logs/"${SLURM_JOB_ID}"-*.err "$dir/slurm.err" 2>/dev/null || true
}
trap 'copy_logs; rm -rf "$TRITON_CACHE_DIR"' EXIT
trap 'exit 143' TERM  # SLURM time limit / scancel

# Array job from launch.py --shards N: task I runs shard I of N.
if [ -n "${SLURM_ARRAY_TASK_ID:-}" ] && [ -n "${BENCH_SHARDS:-}" ]; then
  set -- "$@" --shard "${SLURM_ARRAY_TASK_ID}/${BENCH_SHARDS}"
fi
python run_flight.py "$@"
