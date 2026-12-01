#!/bin/bash
#SBATCH --job-name=dmrg-ritz96b
#SBATCH --partition=general-gpu
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH --output=logs/ritz96b-%j.out
#SBATCH --error=logs/ritz96b-%j.out
# YC6 96 spins S_z = 1 K = 0, D = 1200: the saved triplets (seeds 0, 1, 2, a test run) with this line's A, B11-13, C31
cd ${EDC_ROOT}/dmrg_gpu/code; R=${EDC_ROOT}/dmrg_gpu/res/ritz96b_$SLURM_JOB_ID; mkdir -p $R; Y=${EDC_ROOT}/dmrg_gpu/res/2st_4680396/yc6_96
export PYTHONDONTWRITEBYTECODE=1 CUPY_CACHE_DIR=${EDC_ROOT}/cupy_cache EDC_CACHE=${EDC_ROOT}/dmrg_gpu/edc_cache OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
nvidia-smi --query-gpu=name --format=csv,noheader; hostname
${EDC_ROOT}/dmrg_gpu/../venv/bin/python explore/second_state/ritz.py 11 3 $R/ritz96b.json gpu $Y/cand2.npz $Y/B11.npz $Y/B12.npz $Y/B13.npz $Y/C31.npz ${EDC_ROOT}/kagome_gap/states/yc6_96_D1200_saved_4680329_Sz1_K0_seed0.npz ${EDC_ROOT}/kagome_gap/states/yc6_96_D1200_saved_4680329_Sz1_K0_seed1.npz ${EDC_ROOT}/kagome_gap/states/yc6_96_D1200_saved_4680329_Sz1_K0_seed2.npz
echo done
