#!/bin/bash
#SBATCH --job-name=edc-glay-chain
#SBATCH --partition=general-gpu,general-short
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=120G
#SBATCH --time=00:30:00
#SBATCH --output=logs/glay-chain-%j.out
#SBATCH --error=logs/glay-chain-%j.err
# Layout engine through the language: 40-site J1-J2, levels and order parameters, then 21 values of J2 (2026-11-22).
D=${EDC_ROOT}
cd $D/code_sub
export PYTHONDONTWRITEBYTECODE=1 CUPY_CACHE_DIR=$D/cupy_cache OMP_NUM_THREADS=8 EDC_CACHE=$D/edc_cache
hostname; nvidia-smi -L; date
P=$D/venv/bin/python
$P explore/glayout/bench_chain.py 36 A1 0 gpu check sub; echo "exit $?"; date
$P explore/glayout/bench_chain.py 40 A1 1 gpu check sub; echo "exit $?"; date
$P explore/glayout/bench_chain.py 40 A1 0 gpu; echo "exit $?"; date
