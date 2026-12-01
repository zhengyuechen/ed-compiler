#!/bin/bash
#SBATCH --job-name=dmrg-ritz104
#SBATCH --partition=general-cpu
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=04:00:00
#SBATCH --output=logs/ritz104-%j.out
#SBATCH --error=logs/ritz104-%j.out
# YC8 104 spins (kagome_cylinder(9, 4)), D = 2400, states of a test run: subspace of the three K = 1 triplets and of the three K = 0
# singlets (overlaps, H matrix, Ritz levels, layer S_z of the Ritz states).  Host engine (the sums have bond 4800; on one H100 the
# environment slabs of YC8 at that bond would not fit), frozen copy dmrg_gpu/v3x (tag dmrg-gpu-v3x).
cd ${EDC_ROOT}/dmrg_gpu/v3x; R=${EDC_ROOT}/dmrg_gpu/res/ritz104_$SLURM_JOB_ID; mkdir -p $R
export PYTHONDONTWRITEBYTECODE=1 EDC_CACHE=${EDC_ROOT}/dmrg_gpu/edc_cache_cpu EDC_DMRG_THREADS=16 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16
hostname; lscpu | grep "Model name"; P=${EDC_ROOT}/dmrg_gpu/../venv/bin/python
echo "== triplets, S_z = 1, K = 1"
$P explore/second_state/ritz.py 9 4 $R/ritz104_t_K1.json ${EDC_ROOT}/kagome_gap/states/yc8_104_D2400_startB_t_4680329_Sz1_K1_seed0.npz ${EDC_ROOT}/kagome_gap/states/yc8_104_D2400_startA_t_4680329_Sz1_K1_seed0.npz ${EDC_ROOT}/kagome_gap/states/yc8_104_D2400_t_4680329_Sz1_K1_seed0.npz
echo "== singlets, S_z = 0, K = 0"
$P explore/second_state/ritz.py 9 4 $R/ritz104_s_K0.json ${EDC_ROOT}/kagome_gap/states/yc8_104_D2400_startA_s_4680329_Sz0_K0_seed0.npz ${EDC_ROOT}/kagome_gap/states/yc8_104_D2400_startB_s_4680329_Sz0_K0_seed0.npz ${EDC_ROOT}/kagome_gap/states/yc8_104_D2400_s_4680329_Sz0_K0_seed0.npz
echo done
