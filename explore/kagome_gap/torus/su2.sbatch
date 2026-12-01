#!/bin/bash
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out
# Kagome gap stage 6: one su2_far.py call ((j, k) layer DMRG with far terms).  --export=ALL,ARGS="check" or ARGS="run 6 2 2 500 0 0 out=x.json";
# add --gres=gpu:h100:1 and gpu=1 for the device product.
D=${EDC_ROOT}; W=$D/kagome_gap; T=$W/code/phys/su2repo; P=$D/venv/bin/python
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK PYTHONDONTWRITEBYTECODE=1 EDC_CACHE=$D/dmrg_gpu/edc_cache CUPY_CACHE_DIR=$D/cupy_cache
cd $W/out/s6su2; hostname; date
$P $T/explore/kagome_gap/torus/su2_far.py $ARGS
date
