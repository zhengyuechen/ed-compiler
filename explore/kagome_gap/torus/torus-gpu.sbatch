#!/bin/bash
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h100:1
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out
# Kagome gap stage 6 (periodic tori, physics study): one torus_gpu.py call on one H100 with the frozen engine $ENGINE (default v3g_1slab: v3gw engine files + the shared-slab hook)
# and the far terms of gpu_far.py.  Submit with --export=ALL,ARGS="check out.json" or ARGS="run 4 4 0 1000 out.json sz=1 K=0 ...".
D=${EDC_ROOT}; W=$D/kagome_gap; V=$D/dmrg_gpu/${ENGINE:-v3g_1slab}; P=$D/venv/bin/python; T=$W/code/phys/torus
export OPENBLAS_NUM_THREADS=1 EDC_DMRG_THREADS=$SLURM_CPUS_PER_TASK OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OMP_WAIT_POLICY=passive PYTHONDONTWRITEBYTECODE=1 EDC_CACHE=$D/dmrg_gpu/edc_cache CUPY_CACHE_DIR=$D/cupy_cache
mkdir -p $W/out/s6torus $W/states/s6torus; cd $W/out/s6torus
hostname; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; cat $V/FROZEN_AT; date
$P $T/torus_gpu.py $V $ARGS
date
