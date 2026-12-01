#!/bin/bash
#SBATCH --job-name=dmrg-yc8-g
#SBATCH --partition=general-gpu
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH --output=logs/yc8g-%j.out
#SBATCH --error=logs/yc8g-%j.out
# v3 against v3g on YC8, 56 spins (kagome_cylinder(5, 4)), K = 0, D = 2400, standard schedule, one H100 (coordinator's request
# 2026-11-24, before the author decides whether the physics study switches): S_z = 0 and 1, seeds 0 and 1, v3 and v3g alternating
# (timed); then one run per code and sector with the memory hook (device memory in use at once).
E=${EDC_ROOT}; B=$E/dmrg_levels; R=$B/res_yc8g; mkdir -p $R; cd $B/code/bench/dmrg_levels
export PYTHONDONTWRITEBYTECODE=1 CUPY_CACHE_DIR=$E/cupy_cache EDC_CACHE=$B/edc_cache_g OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=1 EDC_DMRG_THREADS=4; P=$E/venv/bin/python
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; hostname; date
for seed in 0 1; do for nup in 28 29; do for w in gpu3 gpu3g; do
  $P yc8_g.py 5 4 2400 $nup 0 $w $seed $R/t_${w}_Sz$((nup-28))_s$seed.json | grep summary | cut -c1-400; done; done; done; date
for nup in 28 29; do for w in gpu3 gpu3g; do
  $P yc8_g.py 5 4 2400 $nup 0 $w 0 $R/m_${w}_Sz$((nup-28)).json mem | grep summary | cut -c1-400; done; done; date
