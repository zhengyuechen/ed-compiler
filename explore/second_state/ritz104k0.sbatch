#!/bin/bash
#SBATCH --job-name=dmrg-ritz104k0
#SBATCH --partition=general-cpu
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=04:00:00
#SBATCH --output=logs/ritz104k0-%j.out
#SBATCH --error=logs/ritz104k0-%j.out
cd ${EDC_ROOT}/dmrg_gpu/v3x2; R=${EDC_ROOT}/dmrg_gpu/res/ritz104k0_$SLURM_JOB_ID; mkdir -p $R
export PYTHONDONTWRITEBYTECODE=1 EDC_CACHE=${EDC_ROOT}/dmrg_gpu/edc_cache_cpu EDC_DMRG_THREADS=16 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16
S=${EDC_ROOT}/kagome_gap/states; hostname; lscpu | grep "Model name"; P=${EDC_ROOT}/dmrg_gpu/../venv/bin/python
# YC8 104 spins, D = 2400, S_z = 1, K = 0: the random-start triplet of a test run and the two states orthogonal to it from a test run
# (k0o1, k0o2; penalty weight 4).  Host engine, frozen copy dmrg_gpu/v3x2.
echo "== triplets, S_z = 1, K = 0, with k0o1 and k0o2 of job 4681801"
$P explore/second_state/ritz.py 9 4 $R/ritz104_t_K0_with_k0o.json $S/yc8_104_D2400_t_4680329_Sz1_K0_seed0.npz $S/orth104_K0_4681801/k0o2.npz $S/orth104_K0_4681801/k0o1.npz
echo done
