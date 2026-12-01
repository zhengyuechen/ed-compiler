#!/bin/bash
#SBATCH --job-name=s4-test2
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --output=logs/s4-test2-%j.out
#SBATCH --error=logs/s4-test2-%j.out
# Stage 4 smoke test of the single-end path on YC8 with 3 rings (32 spins), D = 400: a triplet, its mirror image continued
# (centre moved from the last layer), both continued into H0 + 0.1 B_L (rehash), and the matrices of bond_matrix.py.
D=${EDC_ROOT}; W=$D/kagome_gap; V=${V:-$D/dmrg_gpu/v3gt}; P=$D/venv/bin/python; J=$SLURM_JOB_ID; O=$W/out/s4test2_$J
export OPENBLAS_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 EDC_CACHE=$D/dmrg_gpu/edc_cache CUPY_CACHE_DIR=$D/cupy_cache EDC_DMRG_THREADS=4
mkdir -p $O; hostname; cat $V/FROZEN_AT; date
S="$P $V/explore/kagome_gap/stage4.py $V"; cd $V
$S new 3 4 400 $O/t.json sz=1 K=1 start=A seed=0 save=$O; echo "exit $?"
$S new 3 4 400 $O/s.json sz=0 K=0 start=A seed=0 save=$O; echo "exit $?"
$P explore/second_state/mirror_states.py 3 4 $O/mir $O/t_Sz1_K1_A0.npz; echo "exit $?"
$S cont 3 4 400 $O/cm.json $O/mir/t_Sz1_K1_A0_M.npz fixed=2 ladders=0; echo "exit $?"
EDC_CACHE=$D/dmrg_gpu/edc_cache_cpu $P explore/second_state/bond_matrix.py 3 4 $O/bl0.json mirror $O/t_Sz1_K1_A0.npz $O/mir/t_Sz1_K1_A0_M.npz; echo "exit $?"
$S cont 3 4 400 $O/p.json $O/t_Sz1_K1_A0.npz $O/mir/t_Sz1_K1_A0_M.npz rehash=1 endL=0.1 save=$O/p; echo "exit $?"
$S cont 3 4 400 $O/ps.json $O/s_Sz0_K0_A0.npz rehash=1 endL=0.1 save=$O/p; echo "exit $?"
EDC_CACHE=$D/dmrg_gpu/edc_cache_cpu $P explore/second_state/bond_matrix.py 3 4 $O/blx.json endL=0.1 $O/p/p_t_Sz1_K1_A0.npz $O/p/p_t_Sz1_K1_A0_M.npz; echo "exit $?"
$P - <<PY
import json, numpy as np
b0=json.load(open('$O/bl0.json')); p=json.load(open('$O/p.json'))['runs']; t=json.load(open('$O/t.json'))['runs'][0]; cm=json.load(open('$O/cm.json'))['runs'][0]; bx=json.load(open('$O/blx.json'))
print('mirror continued: E_source - E(t) = %.1e, overlap with source %.6f, E after 2 closings - E(t) = %.1e'%(cm['E_source']-t['E'], cm['overlap_with_source'], cm['E']-t['E']))
for i,r in enumerate(p):
    print('rehash %s: E_source(x) - E0 - x <B_L> = %.1e  (x <B_L> = %.6f); E(x) = %.8f, overlap with source %.5f'%(r['name'], r['E_source']-b0['E'][i]-0.1*b0['BL'][i][i], 0.1*b0['BL'][i][i], r['E'], r['overlap_with_source']))
print('first order in the span {t, t_M}: levels of H0 + 0.1 B_L:', np.round(np.linalg.eigvalsh(np.linalg.solve(np.linalg.cholesky(np.array(b0['S'])), np.linalg.solve(np.linalg.cholesky(np.array(b0['S'])), (np.array(b0['H'])+0.1*np.array(b0['BL'])).T).T)), 8))
print('Ritz levels of the continued states under H(x):', np.round(bx['ritz_levels'], 8), ' diagonal:', np.round(bx['E'], 8), ' file energies:', [round(r['E'], 8) for r in p])
PY
date
