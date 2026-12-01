#!/bin/bash
#SBATCH --job-name=dmrg-mirror104k0
#SBATCH --partition=general-cpu
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=06:00:00
#SBATCH --output=logs/mirror104k0-%j.out
#SBATCH --error=logs/mirror104k0-%j.out
# YC8 104 spins (kagome_cylinder(9, 4)), D = 2400, S_z = 1, K = 0: exact mirror images of the patterned-start triplet A0
# (a test run, left-heavy) and of the random-start triplet t; then the Hamiltonian in the span of A0, A0', B0 (job
# 4681924, symmetric), t, t', k0o2, k0o1, leading blocks first.  Host engine, frozen copy v3m.
cd ${EDC_ROOT}/dmrg_gpu/v3m; R=${EDC_ROOT}/dmrg_gpu/res/mirror104k0_$SLURM_JOB_ID; mkdir -p $R
export PYTHONDONTWRITEBYTECODE=1 EDC_CACHE=${EDC_ROOT}/dmrg_gpu/edc_cache_cpu EDC_DMRG_THREADS=16 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16
S=${EDC_ROOT}/kagome_gap/states; M=$S/mirror; mkdir -p $M; hostname; lscpu | grep "Model name"; P=${EDC_ROOT}/venv/bin/python
A0=$S/yc8_104_D2400_startA_t0_4681924_Sz1_K0_seed0; B0=$S/yc8_104_D2400_startB_t0_4681924_Sz1_K0_seed0; T=$S/yc8_104_D2400_t_4680329_Sz1_K0_seed0; O=$S/orth104_K0_4681801
echo "== mirror images"
$P explore/second_state/mirror_states.py 9 4 $M $A0.npz $T.npz
echo "== K = 0 span: A0, A0', B0, t, t', k0o2, k0o1"
$P explore/second_state/ritz.py 9 4 $R/ritz104_K0_mirror.json $A0.npz $M/$(basename $A0)_M.npz $B0.npz $T.npz $M/$(basename $T)_M.npz $O/k0o2.npz $O/k0o1.npz
echo done
