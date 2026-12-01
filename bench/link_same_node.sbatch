#!/bin/bash
#SBATCH --job-name=edc-link-local
#SBATCH --account=<your-account>
#SBATCH --partition=general-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:h100:2
#SBATCH --time=02:00:00
set -euo pipefail
export LD_LIBRARY_PATH="${EDC_ROOT}/nccl/site/nvidia/nccl/lib:${LD_LIBRARY_PATH:-}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export CUPY_CACHE_DIR=${EDC_ROOT}/cupy_cache
# Do not use --gpus-per-task: each task must see both allocated GPUs.
for backend in ipc nccl tcp; do
  srun --ntasks=2 --cpus-per-task=4 --gpu-bind=none ${EDC_ROOT}/venv/bin/python bench/link_bench.py --json "link_same_node_${SLURM_JOB_ID}_${backend}.json" --backend "$backend" "$@"
done
