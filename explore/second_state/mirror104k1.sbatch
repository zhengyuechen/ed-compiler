#!/bin/bash
#SBATCH --job-name=dmrg-mirror104
#SBATCH --partition=general-cpu
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=06:00:00
#SBATCH --output=logs/mirror104-%j.out
#SBATCH --error=logs/mirror104-%j.out
# YC8 104 spins (kagome_cylinder(9, 4)), D = 2400, S_z = 1, K = 1: exact mirror images of the left-heavy triplets B, A
# and k1p1 ; then the Hamiltonian in the span of B, B', A, A', k1o1, k1p1, k1p1'
# (leading blocks first: the 5-state block B, B', A, A', k1o1 is complete after 10 pairs).  Host engine, frozen copy v3m.
cd ${EDC_ROOT}/dmrg_gpu/v3m; R=${EDC_ROOT}/dmrg_gpu/res/mirror104_$SLURM_JOB_ID; mkdir -p $R
export PYTHONDONTWRITEBYTECODE=1 EDC_CACHE=${EDC_ROOT}/dmrg_gpu/edc_cache_cpu EDC_DMRG_THREADS=16 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16
S=${EDC_ROOT}/kagome_gap/states; M=$S/mirror; mkdir -p $M; hostname; lscpu | grep "Model name"; P=${EDC_ROOT}/venv/bin/python
B=$S/yc8_104_D2400_startB_t_4680329_Sz1_K1_seed0; A=$S/yc8_104_D2400_startA_t_4680329_Sz1_K1_seed0; K1=$S/orth104_K1p_4681801/k1p1
echo "== mirror images"
$P explore/second_state/mirror_states.py 9 4 $M $B.npz $A.npz $K1.npz
echo "== K = 1 span: B, B', A, A', k1o1, k1p1, k1p1'"
$P explore/second_state/ritz.py 9 4 $R/ritz104_K1_mirror.json $B.npz $M/$(basename $B)_M.npz $A.npz $M/$(basename $A)_M.npz $S/orth104_K1_4681086/k1o1.npz $K1.npz $M/k1p1_M.npz
echo done
