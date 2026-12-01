#!/bin/bash
#SBATCH --account=<your-account>
#SBATCH --partition=general-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out
# Infinite YC8 reference with TeNPy.  sbatch --export=ALL,ARGS="out_name chi1:chi2:... [Ly=4] [Lx=2]" (no commas: sbatch splits --export on them) tenpy_yc8.sbatch
D=${EDC_ROOT}; W=$D/kagome_inf; mkdir -p $W/out $W/logs
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 PYTHONDONTWRITEBYTECODE=1
set -- $ARGS; name=$1; shift
hostname; lscpu | grep "Model name"; date
$D/venv_tenpy/bin/python $W/code/tenpy_yc8_gs.py $W/out/${name}_$SLURM_JOB_ID "$@"
date
