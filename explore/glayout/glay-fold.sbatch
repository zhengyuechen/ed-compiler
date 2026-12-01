#!/bin/bash
#SBATCH --job-name=edc-glay-fold
#SBATCH --partition=general-gpu,general-short
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=120G
#SBATCH --time=00:30:00
#SBATCH --output=logs/glay-fold-%j.out
#SBATCH --error=logs/glay-fold-%j.err
# Layout engine through the language: 40-site J1-J2, levels and order parameters, then 21 values of J2 (2026-11-22).
D=${EDC_ROOT}
cd $D/code_sub
export PYTHONDONTWRITEBYTECODE=1 CUPY_CACHE_DIR=$D/cupy_cache OMP_NUM_THREADS=8 EDC_CACHE=$D/edc_cache
hostname; nvidia-smi -L; date
P=$D/venv/bin/python
$P explore/glayout/bench_engine.py kagome 2,2,-2,4 1,0.12 18:18 19:2 19:0 nosub fold=table,fly,scatter; echo "exit $?"; date
$P explore/glayout/bench_engine.py square 6,2,-2,6 1,0.5 20:0 nosub fold=table,fly,scatter; echo "exit $?"; date
$P explore/glayout/bench_engine.py square 6,2,-2,6 1,0.5 21:15:check nosub fold=scatter tol=1e-10; echo "exit $?"; date
$P test_glayout.py gpu quick; echo "exit $?"; date
