#!/bin/bash
# Regression run (bench/regression.py) of the checkout in $1 on one H100; results in $1/regression.json and .log.
#SBATCH --job-name=edc-regress
#SBATCH --account=<your-account>
#SBATCH --partition=general-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=200G
#SBATCH --time=10:00:00
#SBATCH --output=logs/regress-%j.out
#SBATCH --error=logs/regress-%j.out
cd "$1"; export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=16 CUPY_CACHE_DIR=${EDC_ROOT}/cupy_cache EDC_CACHE=/tmp/edc_cache_$SLURM_JOB_ID
hostname; nvidia-smi -L; date
${EDC_ROOT}/venv/bin/python -u bench/regression.py "$1/regression.json" ${@:2}
date
