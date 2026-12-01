#!/bin/bash
#SBATCH --job-name=dmrg-mirror96
#SBATCH --partition=general-cpu
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --output=logs/mirror96-%j.out
#SBATCH --error=logs/mirror96-%j.out
# YC6 96 spins (kagome_cylinder(11, 3)), D = 2400, S_z = 1, K = 0: the exact mirror image of B ; then
# the span of A, B, B', c1 (c1 of a test run looked like B's mirror; is it?).  Host engine, frozen copy v3m.
cd ${EDC_ROOT}/dmrg_gpu/v3m; R=${EDC_ROOT}/dmrg_gpu/res/mirror96_$SLURM_JOB_ID; mkdir -p $R
export PYTHONDONTWRITEBYTECODE=1 EDC_CACHE=${EDC_ROOT}/dmrg_gpu/edc_cache_cpu EDC_DMRG_THREADS=16 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16
S=${EDC_ROOT}/kagome_gap/states; M=$S/mirror; mkdir -p $M; hostname; lscpu | grep "Model name"; P=${EDC_ROOT}/venv/bin/python
Y=${EDC_ROOT}/dmrg_gpu/res/2st_4680396/yc6_96; C=${EDC_ROOT}/dmrg_gpu/res/cl2400_4680868
cp $Y/A_D2400.npz $M/A96_D2400_4680396.npz; cp $Y/B_D2400.npz $M/B96_D2400_4680396.npz; cp $C/c1.npz $M/c1_96_D2400_4680868.npz
echo "== mirror images"
$P explore/second_state/mirror_states.py 11 3 $M $M/B96_D2400_4680396.npz $M/A96_D2400_4680396.npz
echo "== D = 2400: A, B, B', c1, A'"
$P explore/second_state/ritz.py 11 3 $R/ritz96_D2400_mirror.json $M/A96_D2400_4680396.npz $M/B96_D2400_4680396.npz $M/B96_D2400_4680396_M.npz $M/c1_96_D2400_4680868.npz $M/A96_D2400_4680396_M.npz
echo done
