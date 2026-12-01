#!/bin/bash
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h100:1
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out
# Stage 6, SU(2) torus: where the time of one 36d step goes on the GPU (device environments) and on the CPU (host engine), same seed and schedule.
D=${EDC_ROOT}; W=$D/kagome_gap; T=$W/code/phys/su2repo; P=$D/venv/bin/python; F=$T/explore/kagome_gap/torus/su2_far_v1.py
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK PYTHONDONTWRITEBYTECODE=1 EDC_CACHE=$D/dmrg_gpu/edc_cache CUPY_CACHE_DIR=$D/cupy_cache
cd $W/out/s6su2; hostname; date
$P $F ladder 6 2 2 0 0 u6-prof-gpu.json Ds=150 close=2 tol=1e-9 gpu=1 gpu_env=1 seed=0; date
$P $F ladder 6 2 2 0 0 u6-prof-cpu.json Ds=150 close=2 tol=1e-9 seed=0; date
