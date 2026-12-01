#!/bin/bash
#SBATCH --job-name=edc-glay-auto
#SBATCH --partition=general-gpu,general-short
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=120G
#SBATCH --time=00:30:00
#SBATCH --output=logs/glay-auto-%j.out
#SBATCH --error=logs/glay-auto-%j.err
# Layout engine through the language: 40-site J1-J2, levels and order parameters, then 21 values of J2 (2026-11-22).
D=${EDC_ROOT}
cd $D/code_sub
export PYTHONDONTWRITEBYTECODE=1 CUPY_CACHE_DIR=$D/cupy_cache OMP_NUM_THREADS=8 EDC_CACHE=$D/edc_cache
hostname; nvidia-smi -L; date
P=$D/venv/bin/python
$P test_glayout.py gpu quick; echo "exit $?"; date
$P explore/glayout/bench_engine.py kagome 2,2,-2,4 1,0.12 19:0 nosub; echo "exit $?"; date
$P explore/glayout/bench_engine.py square 6,2,-2,6 1,0.5 21:15 nosub; echo "exit $?"; date
$P edc_cli.py examples/kagome36_layout.edc; echo "exit $?"; date
