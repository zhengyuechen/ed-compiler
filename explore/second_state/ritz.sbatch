#!/bin/bash
#SBATCH --job-name=dmrg-ritz
#SBATCH --partition=general-gpu
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --output=logs/ritz-%j.out
#SBATCH --error=logs/ritz-%j.out
# YC6, 96 spins, S_z = 1, K = 0, D = 1200: overlap and Hamiltonian matrices of the saved states of a test run, Ritz levels
B=${EDC_ROOT}/dmrg_gpu; cd $B/code; R=$B/res/ritz_$SLURM_JOB_ID; mkdir -p $R; Y=$B/res/2st_4680396/yc6_96
export PYTHONDONTWRITEBYTECODE=1 CUPY_CACHE_DIR=${EDC_ROOT}/cupy_cache EDC_CACHE=$B/edc_cache OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; hostname; P=$B/../venv/bin/python
$P bench/dmrg_gpu/ritz_check.py gpu
$P explore/second_state/ritz.py 11 3 $R/yc6_96_D1200.json gpu $Y/cand2.npz $Y/B11.npz $Y/B12.npz $Y/B13.npz $Y/C31.npz $Y/cand1.npz $Y/notB21.npz $Y/notB22.npz $Y/cand0.npz
echo done
