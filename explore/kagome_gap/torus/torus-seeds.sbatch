#!/bin/bash
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h100:1
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out
# Kagome gap stage 6: the same torus ladder from several random starts (seeds $SEEDS, colon-separated) on one H100, one after the other:
# the spread over starts at equal D, against which differences between momentum sectors are read.
#   sbatch --job-name=NAME ... --export=ALL,TORUS="4 4 0",SZ=1,K=0,DS=1000:2000,SEEDS=1:2:3 torus-seeds.sbatch
D=${EDC_ROOT}; W=$D/kagome_gap; V=$D/dmrg_gpu/${ENGINE:-v3g_1slab}; P=$D/venv/bin/python; T=$W/code/phys/torus2
export OPENBLAS_NUM_THREADS=1 EDC_DMRG_THREADS=$SLURM_CPUS_PER_TASK OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OMP_WAIT_POLICY=passive PYTHONDONTWRITEBYTECODE=1 EDC_CACHE=$D/dmrg_gpu/edc_cache CUPY_CACHE_DIR=$D/cupy_cache
mkdir -p $W/out/s6torus; cd $W/out/s6torus; hostname; cat $V/FROZEN_AT; date
for s in ${SEEDS//:/ }; do
  $P $T/torus_gpu.py $V ladder $TORUS $SLURM_JOB_NAME-seed$s.json sz=$SZ K=$K Ds=$DS cls=far3 close=${CLOSE:-10} tol=1e-5 seed=$s farexp=${FAREXP:-0}; date
done
