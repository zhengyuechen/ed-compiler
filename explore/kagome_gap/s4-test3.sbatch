#!/bin/bash
#SBATCH --job-name=s4-test3
#SBATCH --account=<your-account>
#SBATCH --partition=general-interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --output=logs/s4-test3-%j.out
#SBATCH --error=logs/s4-test3-%j.out
# Smoke test of s4_orth.py (continue a saved state orthogonal to saved states) on YC6 with 3 rings (24 spins), S_z = 1, K = 1,
# D = 400: the lowest state, then from a second saved state the lowest state orthogonal to it (exact second level
# 0.00067 above), then the third level orthogonal to both, started from the lowest state itself.
D=${EDC_ROOT}; W=$D/kagome_gap; V=${V:-$D/dmrg_gpu/v3gx}; P=$D/venv/bin/python; J=$SLURM_JOB_ID; O=$W/out/s4test3_$J
export OPENBLAS_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 EDC_CACHE=$D/dmrg_gpu/edc_cache CUPY_CACHE_DIR=$D/cupy_cache
mkdir -p $O; hostname; cat $V/FROZEN_AT; date
S="$P $V/explore/kagome_gap/stage4.py $V"; X="$P $V/explore/kagome_gap/s4_orth.py $V"
$S new 3 3 400 $O/a.json sz=1 K=1 start=A seed=0 save=$O; echo "exit $?"
$S new 3 3 400 $O/b.json sz=1 K=1 start=random seed=1 ladders=1 close=2 save=$O; echo "exit $?"
$X 3 3 400 $O/f0.json $O/b_Sz1_K1_random1.npz $O/a_Sz1_K1_A0.npz weight=0 maxit=40 ladders=1 save=$O name=f0 show=1,3; echo "exit $?"
$S cont 3 3 400 $O/f1.json $O/b_Sz1_K1_random1.npz ladders=1; echo "exit $?"
$X 3 3 400 $O/o1.json $O/b_Sz1_K1_random1.npz $O/a_Sz1_K1_A0.npz save=$O name=o1; echo "exit $?"
$X 3 3 400 $O/o2.json $O/a_Sz1_K1_A0.npz $O/a_Sz1_K1_A0.npz $O/o1.npz save=$O name=o2; echo "exit $?"
$P - <<PY
import json
f0=json.load(open('$O/f0.json'))['runs'][0]; f1=json.load(open('$O/f1.json'))['runs'][0]
print('free continuation, s4_orth weight=0 against stage4 cont: energies per sweep differ by at most %.1e over %d sweeps; final %.10f %.10f'%(max(abs(x['E']-y['E']) for x,y in zip(f0['sweeps'],f1['sweeps'])), min(len(f0['sweeps']),len(f1['sweeps'])), f0['E'], f1['E']))
a=json.load(open('$O/a.json'))['runs'][0]; o1=json.load(open('$O/o1.json'))['runs'][0]; o2=json.load(open('$O/o2.json'))['runs'][0]
print('levels found: %.10f %.10f %.10f'%(a['E'], o1['E'], o2['E'])); print('o1: overlaps of the start with the base', o1['overlaps_start_with_base'], '-> at the end', o1['overlaps_with_base'], 'with the start', o1['overlap_with_start'])
print('o2: start = the base state itself: overlaps at the start', o2['overlaps_start_with_base'], '-> at the end', o2['overlaps_with_base'])
PY
date
