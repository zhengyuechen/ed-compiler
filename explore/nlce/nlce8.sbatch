#!/bin/bash
#SBATCH --job-name=edc-nlce8
#SBATCH --partition=general-gpu,general-short
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=120G
#SBATCH --time=00:30:00
#SBATCH --output=logs/nlce8-%j.out
#SBATCH --error=logs/nlce8-%j.err
# NLCE on kagome, triangle expansion to order 8: full diagonalisation of the 34 clusters on one H100 (2026-11-22).
D=${EDC_ROOT}
cd $D/code_sub/explore/nlce
export PYTHONDONTWRITEBYTECODE=1 CUPY_CACHE_DIR=$D/cupy_cache OMP_NUM_THREADS=16
hostname; nvidia-smi -L; date
$D/venv/bin/python nlce_kagome.py solve 8 $D/results/nlce_kagome_order8.npz gpu; echo "exit $?"; date
