#!/bin/bash
#SBATCH --job-name=dmrg-ritz132
#SBATCH --partition=general-gpu
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH --output=logs/ritz132-%j.out
#SBATCH --error=logs/ritz132-%j.out
# YC6 132 spins (kagome_cylinder(15, 3)), S_z = 1, K = 0, D = 1200, states of a test run: the left-heavy triplet (seed 0), its mirror image
# (start B) and the symmetric one (seed 2): <L|R>, <L|H|R>, Ritz levels, layer S_z of the Ritz states; then <S^2> of all yc6_132 files.
# Frozen copy dmrg_gpu/v3x.
cd ${EDC_ROOT}/dmrg_gpu/v3x; R=${EDC_ROOT}/dmrg_gpu/res/ritz132_$SLURM_JOB_ID; mkdir -p $R
export PYTHONDONTWRITEBYTECODE=1 CUPY_CACHE_DIR=${EDC_ROOT}/cupy_cache EDC_CACHE=${EDC_ROOT}/dmrg_gpu/edc_cache OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
nvidia-smi --query-gpu=name --format=csv,noheader; hostname; P=${EDC_ROOT}/dmrg_gpu/../venv/bin/python
$P explore/second_state/ritz.py 15 3 $R/ritz132.json gpu ${EDC_ROOT}/kagome_gap/states/yc6_132_D1200_saved_t_4680652_Sz1_K0_seed0.npz ${EDC_ROOT}/kagome_gap/states/yc6_132_D1200_saved_tB_4680652_Sz1_K0_seed0.npz ${EDC_ROOT}/kagome_gap/states/yc6_132_D1200_saved_t_4680652_Sz1_K0_seed2.npz
(cd $R && $P ${EDC_ROOT}/dmrg_gpu/v3x/explore/second_state/spin_of_saved.py ${EDC_ROOT}/dmrg_gpu/v3x/explore/outside-reply-dmrg-reuse/package gpu ${EDC_ROOT}/kagome_gap/states/yc6_132_*.npz)
echo done
