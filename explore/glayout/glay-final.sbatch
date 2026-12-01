#!/bin/bash
#SBATCH --job-name=edc-glay-final
#SBATCH --partition=general-gpu,general-short
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=120G
#SBATCH --time=00:30:00
#SBATCH --output=logs/glay-final-%j.out
#SBATCH --error=logs/glay-final-%j.err
# Layout engine (edc_glayout.py) on one H100 (2026-11-22).
D=${EDC_ROOT}
cd $D/code_sub
export PYTHONDONTWRITEBYTECODE=1 CUPY_CACHE_DIR=$D/cupy_cache OMP_NUM_THREADS=8 EDC_CACHE=$D/edc_cache
hostname; nvidia-smi -L; date
P=$D/venv/bin/python
$P explore/glayout/bench_engine.py kagome 2,2,-2,4 1 18:18 19:5 19:2 19:0 nosub; echo "exit $?"; date
$P explore/glayout/bench_engine.py kagome 2,2,-2,4 1,0.12 18:0 19:5 19:2 19:0 nosub; echo "exit $?"; date
$P explore/glayout/bench_engine.py square 6,2,-2,6 1,0.5 20:0:check tol=1e-12 nosub; echo "exit $?"; date
$P explore/glayout/bench_engine.py triangular 6,0,0,6 1,0.1 18:0 18:32 nosub; echo "exit $?"; date
$P explore/glayout/bench_engine.py square 6,0,0,6 1,0.5 18:0 18:28 nosub; echo "exit $?"; date
$P test_glayout.py gpu quick; echo "exit $?"
date
