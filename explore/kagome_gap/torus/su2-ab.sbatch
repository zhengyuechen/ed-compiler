#!/bin/bash
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h100:1
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out
# Stage 6, SU(2) torus: on ONE H100, the 12-site ED check with device environments, then 36d S = 0, K = 0 with the same seed and schedule,
# environments on the host (su2-far-gpu-v0) and on the device (su2-far-gpu-v1-env): environment seconds, seconds per D, pool peak, energies.
D=${EDC_ROOT}; W=$D/kagome_gap; T=$W/code/phys/su2repo; P=$D/venv/bin/python; F=$T/explore/kagome_gap/torus/su2_far_v1.py
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK PYTHONDONTWRITEBYTECODE=1 EDC_CACHE=$D/dmrg_gpu/edc_cache CUPY_CACHE_DIR=$D/cupy_cache
cd $W/out/s6su2; hostname; nvidia-smi --query-gpu=name --format=csv,noheader; date
$P $F check gpuenv; date
for e in 1 0; do $P $F ladder 6 2 2 0 0 u6-ab-env$e.json Ds=300 close=3 tol=1e-9 gpu=1 gpu_env=$e seed=0; date; done
