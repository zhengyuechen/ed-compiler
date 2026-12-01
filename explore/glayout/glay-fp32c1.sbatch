#!/bin/bash
#SBATCH --job-name=edc-glay-fp32c1
#SBATCH --partition=general-gpu,general-short
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=200G
#SBATCH --time=00:30:00
#SBATCH --output=logs/glay-fp32c1-%j.out
#SBATCH --error=logs/glay-fp32c1-%j.err
# Layout engine with single-precision vectors (sums in double): tests, then time, device memory and energies of three
# blocks against double precision (2026-11-22/23).
D=${EDC_ROOT}
cd $D/code_sub
export PYTHONDONTWRITEBYTECODE=1 CUPY_CACHE_DIR=$D/cupy_cache OMP_NUM_THREADS=8 EDC_CACHE=$D/edc_cache
hostname; nvidia-smi -L; date
P=$D/venv/bin/python
$P test_glayout.py gpu quick 2>&1 | tail -4; echo "exit $?"; date
$P explore/glayout/bench_chain.py 42 A1 1 gpu check fp32 host; echo "exit $?"; date
