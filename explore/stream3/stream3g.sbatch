#!/bin/bash
#SBATCH --job-name=edc-stream3g
#SBATCH --partition=general-gpu,general-short
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=96G
#SBATCH --time=00:30:00
#SBATCH --output=logs/stream3g-%j.out
#SBATCH --error=logs/stream3g-%j.err
# Product without lattice symmetry in a layout with local loads, kagome 36 sites, one H100 (2026-11-22).
D=${EDC_ROOT}
cd $D/code_sub/explore/stream3
export PYTHONDONTWRITEBYTECODE=1 CUPY_CACHE_DIR=$D/cupy_cache OMP_NUM_THREADS=8
hostname; nvidia-smi -L; date
P=$D/venv/bin/python
$P stream3g.py check; echo "exit $?"
$P stream3g.py time 2,2,-2,4 30,28,26 1; echo "exit $?"
$P stream3g.py time 2,2,-2,4 24 1 lanczos=140; echo "exit $?"
$P stream3g.py time 2,2,-2,4 24 1,0.1; echo "exit $?"
$P stream3g.py time 2,2,-2,4 22 1; echo "exit $?"
$P stream3g.py time 2,2,-2,4 24,22,20 1 fp32; echo "exit $?"
$P stream3g.py time 2,2,-2,4 18 1 fp32; echo "exit $?"
date
