#!/bin/bash
#SBATCH --job-name=dmrg-pair132
#SBATCH --partition=general-gpu
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=96G
#SBATCH --time=02:30:00
#SBATCH --output=logs/pair132-%j.out
#SBATCH --error=logs/pair132-%j.out
# YC6 132 spins, S_z = 1, K = 0: does the mirror splitting 5.4e-4 (D = 1200, a test run) hold at D = 2400?  L (seed 0) continued at
# D = 2400; R (start B) continued as the lowest state orthogonal to it; 2 x 2 subspace.  Code: dmrg_gpu/code at the commit of this script.
cd ${EDC_ROOT}/dmrg_gpu/code; R=${EDC_ROOT}/dmrg_gpu/res/pair132_$SLURM_JOB_ID; mkdir -p $R
export PYTHONDONTWRITEBYTECODE=1 CUPY_CACHE_DIR=${EDC_ROOT}/cupy_cache EDC_CACHE=${EDC_ROOT}/dmrg_gpu/edc_cache OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
nvidia-smi --query-gpu=name --format=csv,noheader; hostname
${EDC_ROOT}/dmrg_gpu/../venv/bin/python explore/second_state/pair_at_D.py 15 3 2400 $R ${EDC_ROOT}/kagome_gap/states/yc6_132_D1200_saved_t_4680652_Sz1_K0_seed0.npz ${EDC_ROOT}/kagome_gap/states/yc6_132_D1200_saved_tB_4680652_Sz1_K0_seed0.npz
echo done
