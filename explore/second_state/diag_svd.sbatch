#!/bin/bash
#SBATCH --job-name=dmrg-diagsvd
#SBATCH --partition=general-gpu
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=logs/diagsvd-%j.out
#SBATCH --error=logs/diagsvd-%j.out
cd ${EDC_ROOT}/dmrg_gpu/code; export PYTHONDONTWRITEBYTECODE=1 CUPY_CACHE_DIR=${EDC_ROOT}/cupy_cache EDC_CACHE=${EDC_ROOT}/dmrg_gpu/edc_cache OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
${EDC_ROOT}/dmrg_gpu/../venv/bin/python explore/second_state/diag_svd.py ${EDC_ROOT}/kagome_gap/states/yc6_132_D1200_saved_t_4680652_Sz1_K0_seed0.npz 15 3 2400
echo done
