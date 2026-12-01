#!/bin/bash
#SBATCH --job-name=edc-link-remote
#SBATCH --account=<your-account>
#SBATCH --partition=general-gpu
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=1
#SBATCH --constraint=H100
#SBATCH --time=02:00:00
set -euo pipefail
export LD_LIBRARY_PATH="${EDC_ROOT}/nccl/site/nvidia/nccl/lib:${LD_LIBRARY_PATH:-}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export CUPY_CACHE_DIR=${EDC_ROOT}/cupy_cache
for backend in tcp nccl; do
  srun --ntasks=2 --ntasks-per-node=1 --cpus-per-task=4 ${EDC_ROOT}/venv/bin/python bench/link_bench.py --json "link_two_nodes_${SLURM_JOB_ID}_${backend}.json" --backend "$backend" "$@"
done
