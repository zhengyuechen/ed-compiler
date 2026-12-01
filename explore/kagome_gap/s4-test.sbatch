#!/bin/bash
#SBATCH --job-name=s4-test
#SBATCH --partition=general-interactive
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=7
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=logs/s4-test-%j.out
#SBATCH --error=logs/s4-test-%j.err
# Stage 4 smoke test of v3gr and stage4.py on YC8 with 3 rings (32 spins; ED: S_z = 0 -14.3968464, S_z = 1 -14.2397261).
D=${EDC_ROOT}; W=$D/kagome_gap; V=${V:-$D/dmrg_gpu/v3gr}; P=$D/venv/bin/python; J=$SLURM_JOB_ID; O=$W/out/s4test_$J
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 EDC_CACHE=$D/dmrg_gpu/edc_cache CUPY_CACHE_DIR=$D/cupy_cache
mkdir -p $O; hostname; cat $V/FROZEN_AT; date
S="$P $V/explore/kagome_gap/stage4.py $V"
$S new 3 4 400 $O/new_s.json sz=0 K=0 start=random seed=0 save=$O; echo "exit $?"
$S new 3 4 400 $O/new_t.json sz=1 K=0 start=A seed=0 save=$O; echo "exit $?"
$S cont 3 4 400 $O/cont_r.json $O/new_t_Sz1_K0_A0.npz cls=r fixed=3; echo "exit $?"
$S cont 3 4 400 $O/cont_g.json $O/new_t_Sz1_K0_A0.npz fixed=3; echo "exit $?"
$S new 3 4 400 $O/end_s.json sz=0 K=0 start=B seed=0 end=0.25 save=$O; echo "exit $?"
$S cont 3 4 400 $O/end_cont.json $O/end_s_Sz0_K0_B0.npz end=0.25; echo "exit $?"
$S new 3 4 400 $O/new_c.json sz=1 K=1 start=C seed=0; echo "exit $?"
$P - <<PY
import json
a=json.load(open('$O/cont_r.json'))['runs'][0]; b=json.load(open('$O/cont_g.json'))['runs'][0]
print('v3r  sweeps', [round(s['E'],12) for s in a['sweeps']]); print('v3gr sweeps', [round(s['E'],12) for s in b['sweeps']])
print('max |dE| per sweep', max(abs(x['E']-y['E']) for x,y in zip(a['sweeps'],b['sweeps'])), 'max |d layer Sz|', max(abs(x-y) for x,y in zip(a['layer_sz'],b['layer_sz'])))
print('k used identical', [x['k'] for x in a['reslog']]==[x['k'] for x in b['reslog']], 'max residual ratio diff', max(abs(x['residual']-y['residual'])/x['tolerance'] for x,y in zip(a['reslog'],b['reslog'])))
PY
date
