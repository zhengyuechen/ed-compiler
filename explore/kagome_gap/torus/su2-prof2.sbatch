#!/bin/bash
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h100:1
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out
# Stage 6, SU(2) torus: the batched through term -- device product against the host heff on every layer (12 sites, 36d), the 12-site ED check,
# then the 36d step of job u6-prof (150 multiplets, same seed and schedule) with the batched product.
D=${EDC_ROOT}; W=$D/kagome_gap; T=$W/code/phys/su2repo; P=$D/venv/bin/python; F=$T/explore/kagome_gap/torus/su2_far_v1.py
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK PYTHONDONTWRITEBYTECODE=1 EDC_CACHE=$D/dmrg_gpu/edc_cache CUPY_CACHE_DIR=$D/cupy_cache
cd $W/out/s6su2; hostname; date
$P $F pcheck 2 2 0 2 0 32 && $P $F pcheck 6 2 2 0 0 120 && $P $F check gpuenv && $P $F ladder 6 2 2 0 0 u6-prof2-gpu.json Ds=150 close=2 tol=1e-9 gpu=1 gpu_env=1 seed=0
date
