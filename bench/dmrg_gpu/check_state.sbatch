#!/bin/bash
#SBATCH --job-name=dmrg-state
#SBATCH --partition=general-gpu
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=64G
#SBATCH --time=00:40:00
#SBATCH --output=logs/state-%j.out
#SBATCH --error=logs/state-%j.out
# on the card, from the frozen copy v3r-state: save / read back, YC6 60 spins and YC8 56 spins, triplet sector
B=${EDC_ROOT}/dmrg_gpu; cd $B/v3r-state/bench/dmrg_gpu; R=$B/res/state_$SLURM_JOB_ID; mkdir -p $R
export PYTHONDONTWRITEBYTECODE=1 CUPY_CACHE_DIR=${EDC_ROOT}/cupy_cache EDC_CACHE=$B/edc_cache OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; hostname; P=$B/../venv/bin/python
$P check_state.py gpu3r 7 3 1200 31 0 $R; $P check_state.py gpu3 7 3 600 30 1 $R; $P check_state.py gpu3r 5 4 1200 29 0 $R; ls -la $R
