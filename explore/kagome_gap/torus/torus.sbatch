#!/bin/bash
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out
# Kagome gap stage 6 (periodic tori, physics study): one block2 SU(2) run.  Submit with
#   sbatch --job-name=NAME --partition=... --cpus-per-task=C --mem=..G --time=... --export=ALL,BONDS=t48_fold,S=0,MS=500x10:1000[,SW=4,FIRST=10,MEM=40,THR=1e-6] torus.sbatch   (MS separated by colons: sbatch splits at commas)
# The run resumes from its own checkpoint (states/s6torus/NAME) when one exists, so the same NAME with a longer MS list continues it.
W=${EDC_ROOT}/kagome_gap; T=$W/code/phys/torus; P=$W/venv_b2/bin/python; N=$SLURM_JOB_NAME
mkdir -p $W/states/s6torus/$N $W/out/s6torus
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK PYTHONDONTWRITEBYTECODE=1
hostname; lscpu | grep "Model name"; date
$P $T/b2_torus.py $T/bonds/$BONDS.json $S $SLURM_CPUS_PER_TASK $W/out/s6torus/$N.json ${MS//:/,} sweeps=${SW:-4} first=${FIRST:-10} mem_gb=${MEM:-40} thr=${THR:-1e-8} dir=$W/states/s6torus/$N resume=1 2>&1 | grep --line-buffered -v "^ *$"
date
