#!/bin/bash
#SBATCH --job-name=edc-glayout-j2
#SBATCH --partition=general-gpu,general-short
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=96G
#SBATCH --time=00:30:00
#SBATCH --output=logs/glayout-j2-%j.out
#SBATCH --error=logs/glayout-j2-%j.err
# General three-layout product against the sub engine, kagome 36 sites (2,2),(-2,4), J2 = 0.12, one H100 (2026-11-22).
D=${EDC_ROOT}
cd $D/code_sub/explore/glayout
export PYTHONDONTWRITEBYTECODE=1 CUPY_CACHE_DIR=$D/cupy_cache OMP_NUM_THREADS=8
hostname; nvidia-smi -L; date
P=$D/venv/bin/python
$P bench.py 2,2,-2,4 1,0.12 18:0:check; echo "exit $?"; date
$P bench.py 2,2,-2,4 1,0.12 19:5; echo "exit $?"; date
$P bench.py 2,2,-2,4 1,0.12 19:2; echo "exit $?"; date
$P bench.py 2,2,-2,4 1,0.12 19:0; echo "exit $?"; date
