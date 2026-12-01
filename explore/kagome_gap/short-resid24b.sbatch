#!/bin/bash
#SBATCH --job-name=kg-s-resid2
#SBATCH --partition=general-short
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=logs/s-resid2-%j.out
#SBATCH --error=logs/s-resid2-%j.err
# Kagome DMRG project, step 1: the two outside packages as shipped, on one H100, on the small cylinders with
# exact answers.  Mirror parity: 24-site YC6 (and native with one more sweep).  Residual correction: its own check,
# then its 32-site YC8 pilot (exact reference inside).
D=${EDC_ROOT}; W=$D/kagome_gap; P=$D/venv/bin/python; J=$SLURM_JOB_ID
export CUPY_CACHE_DIR=$D/cupy_cache EDC_CACHE=$D/edc_cache PYTHONDONTWRITEBYTECODE=1
D=${EDC_ROOT}; W=$D/kagome_gap; P=$D/venv/bin/python; J=$SLURM_JOB_ID
export CUPY_CACHE_DIR=$D/cupy_cache EDC_CACHE=$D/edc_cache PYTHONDONTWRITEBYTECODE=1
hostname; nvidia-smi --query-gpu=uuid,name --format=csv,noheader; date
R=$W/attach/kagome_dmrg_study; cd $R
export EDC_REPO=$W/repo PYTHONPATH="$W/repo" OMP_NUM_THREADS=4 EDC_DMRG_THREADS=4 OPENBLAS_NUM_THREADS=1

$P ris/pilot.py --out $W/runs/$J-yc8-24 --cells 4 --rings 2 --ends cell --D 64 96; echo "exit $?"; date
