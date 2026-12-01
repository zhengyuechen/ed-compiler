#!/bin/bash
#SBATCH --job-name=ed-layout3e
#SBATCH --partition=general-gpu
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=logs/layout3e-%j.out
#SBATCH --error=logs/layout3e-%j.err
# engine=layout3 through the model language: test file with the GPU part, then the 36-site example (2026-11-22)
D=${EDC_ROOT}
cd $D/code_layout3
export PYTHONDONTWRITEBYTECODE=1 CUPY_CACHE_DIR=$D/cupy_cache EDC_CACHE=$D/edc_cache_layout3 OMP_NUM_THREADS=8
hostname; nvidia-smi -L; date
$D/venv/bin/python test_layout3.py gpu; echo "exit $?"
$D/venv/bin/python edc_cli.py examples/kagome36_layout3.edc; echo "exit $?"; date
