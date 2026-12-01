#!/bin/bash
#SBATCH --job-name=dmrg-mirror132
#SBATCH --partition=general-cpu
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=04:00:00
#SBATCH --output=logs/mirror132-%j.out
#SBATCH --error=logs/mirror132-%j.out
# YC6 132 spins (kagome_cylinder(15, 3)), S_z = 1, K = 0: the exact mirror image of the left-heavy state L, at
# D = 2400 (L continued in a test run) and at D = 1200, then the Hamiltonian in the span of L and its image
# (and the orthogonal state R of 4681813): clean even and odd levels of the mirror pair.  Host engine, frozen copy v3m.
cd ${EDC_ROOT}/dmrg_gpu/v3m; R=${EDC_ROOT}/dmrg_gpu/res/mirror132_$SLURM_JOB_ID; mkdir -p $R
export PYTHONDONTWRITEBYTECODE=1 EDC_CACHE=${EDC_ROOT}/dmrg_gpu/edc_cache_cpu EDC_DMRG_THREADS=16 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16
S=${EDC_ROOT}/kagome_gap/states; Q=${EDC_ROOT}/dmrg_gpu/res/pair132_4681813; M=$S/mirror; hostname; lscpu | grep "Model name"; P=${EDC_ROOT}/venv/bin/python
mkdir -p $M; cp $Q/state0.npz $M/L132_D2400_4681813.npz; cp $Q/state1.npz $M/R132_D2400_4681813.npz
echo "== mirror images"
$P explore/second_state/mirror_states.py 15 3 $M $M/L132_D2400_4681813.npz $S/yc6_132_D1200_saved_t_4680652_Sz1_K0_seed0.npz
echo "== D = 2400: L, its image, R"
$P explore/second_state/ritz.py 15 3 $R/ritz132_D2400_mirror.json $M/L132_D2400_4681813.npz $M/L132_D2400_4681813_M.npz $M/R132_D2400_4681813.npz
echo "== D = 1200: L and its image"
$P explore/second_state/ritz.py 15 3 $R/ritz132_D1200_mirror.json $S/yc6_132_D1200_saved_t_4680652_Sz1_K0_seed0.npz $M/yc6_132_D1200_saved_t_4680652_Sz1_K0_seed0_M.npz
echo done
