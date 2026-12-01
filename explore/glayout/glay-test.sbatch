#!/bin/bash
#SBATCH --job-name=edc-glay-test
#SBATCH --partition=general-gpu,general-short
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=120G
#SBATCH --time=00:30:00
#SBATCH --output=logs/glay-test-%j.out
#SBATCH --error=logs/glay-test-%j.err
# Layout engine (edc_glayout.py) on one H100 (2026-11-22).
D=${EDC_ROOT}
cd $D/code_sub
export PYTHONDONTWRITEBYTECODE=1 CUPY_CACHE_DIR=$D/cupy_cache OMP_NUM_THREADS=8 EDC_CACHE=$D/edc_cache
hostname; nvidia-smi -L; date
P=$D/venv/bin/python
$P test_glayout.py gpu quick; echo "exit $?"; date
$P explore/glayout/bench_engine.py kagome 2,2,-2,4 1 18:18:check tol=1e-13 nostored; echo "exit $?"; date
$P explore/glayout/bench_engine.py kagome 2,2,-2,4 1,0.12 18:0:check tol=1e-13 nostored; echo "exit $?"; date
$P explore/glayout/bench_engine.py kagome 2,2,-2,4 1,0.12 19:2 19:0 nosub; echo "exit $?"
date
