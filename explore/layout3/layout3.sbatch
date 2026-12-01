#!/bin/bash
#SBATCH --job-name=ed-layout3
#SBATCH --partition=general-gpu
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=logs/layout3-%j.out
#SBATCH --error=logs/layout3-%j.err
# Three-layout product prototype against the existing engine, same sector, one H100 (2026-11-22).
D=${EDC_ROOT}
cd $D/code_layout3/explore/layout3
export PYTHONDONTWRITEBYTECODE=1 CUPY_CACHE_DIR=$D/cupy_cache EDC_CACHE=$D/edc_cache_layout3 OMP_NUM_THREADS=8
hostname; nvidia-smi -L; date
$D/venv/bin/python layout3_proto.py gpu 3,0,0,2 baseline; echo "exit $?"; date
$D/venv/bin/python layout3_proto.py gpu 3,0,0,4 baseline; echo "exit $?"; date
