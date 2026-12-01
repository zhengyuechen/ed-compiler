#!/bin/bash
#SBATCH --job-name=dmrg-cpu64b
#SBATCH --partition=general-cpu
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --exclusive
#SBATCH --mem=400G
#SBATCH --time=10:00:00
#SBATCH --output=logs/cpu64b-%j.out
#SBATCH --error=logs/cpu64b-%j.out
# Step 2 (paired) of the 64-core comparison, after three points:
#   a. the configuration is the fastest on the whole node, whatever its thread count: every pilot configuration within 15 %
#      of the best D = 600 singlet time (pilot of job $PILOT) is timed again on ONE full sweep at D = 1200 (after the two
#      warm-up sweeps); the shortest D = 1200 sweep wins.  CAND overrides the candidate list ("cores:omp:blas ...").
#   b. block2 SU(2), 64 threads, two sample points on this node (S = 0 at 700 multiplets, S = 1 at 300) to calibrate the node
#      against a test run
#   c. our code with the chosen configuration at D = 1200 and D = 2400, S_z = 0 and 1 (D = 600 is in the pilot)
E=${EDC_ROOT}; B=$E/dmrg_cpu64; W=$E/kagome_gap; J=$SLURM_JOB_ID; R=$B/res/$J; mkdir -p $R; cd $B/code/bench/dmrg_gpu
export PYTHONDONTWRITEBYTECODE=1 EDC_CACHE=$B/edc_cache_$J OMP_PROC_BIND=false
hostname; lscpu | grep -E "Model name|^CPU\(s\)"; date
run() {  # run <name> <cores> <omp threads> <blas threads> <D> <nup>
  taskset -c 0-$(($2-1)) env EDC_DMRG_THREADS=$3 OMP_NUM_THREADS=$3 OPENBLAS_NUM_THREADS=$4 MKL_NUM_THREADS=$4 \
    /usr/bin/time -f "wall %e s, peak RSS %M KiB" $E/venv/bin/python bench60.py $5 host $6 0 $R/$1.json "$2 cores, omp $3, blas $4" 2>&1 | grep -E "wall|Traceback|Error" | sed "s/^/$1: /"
  date
}
# pilot on this node (replaces the rest of a test run's pilot, stopped after its two 8-core points: BLAS threads with one
# library thread took 359 s against 129 s for the OpenMP loop, so that way is kept as one 64-core point only)
echo "== pilot"
for n in 8 32 64; do for nup in 30 31; do run pilot_omp_c${n}_Sz$((nup-30)) $n $n 1 600 $nup; done; done
run pilot_blas_c64_Sz0 64 1 64 600 30
run pilot_mixed_c64_Sz0 64 8 8 600 30
PILOT=$J
if [ -z "$CAND" ]; then CAND=$($E/venv/bin/python - $B/res/$PILOT <<'PY'
import sys, json, glob, re
t = {}
for f in glob.glob(sys.argv[1] + '/pilot_*_Sz0.json'):
    s = json.load(open(f))['summary']; c, o, b = (int(x) for x in re.match(r'(\d+) cores, omp (\d+), blas (\d+)', s['tag']).groups()); t[(c, o, b)] = s['total_seconds']
best = min(t.values()); print(' '.join(f'{c}:{o}:{b}' for (c, o, b), v in sorted(t.items(), key=lambda kv: kv[1]) if v <= 1.15*best))
PY
); fi
echo "== candidates (cores:omp:blas): $CAND"
if [ $(echo $CAND | wc -w) -gt 1 ]; then
  for c in $CAND; do IFS=: read n o l <<< "$c"; SWEEPS=1 run recheck_D1200_c${n}_o${o}_b${l} $n $o $l 1200 30; done
  CH=$($E/venv/bin/python - $R <<'PY'
import sys, json, glob, re
t = {}
for f in glob.glob(sys.argv[1] + '/recheck_D1200_*.json'):
    j = json.load(open(f)); c, o, b = re.match(r'(\d+) cores, omp (\d+), blas (\d+)', j['summary']['tag']).groups(); t[f'{c}:{o}:{b}'] = j['sweeps'][-1]['seconds']
for k, v in sorted(t.items(), key=lambda kv: kv[1]):
    print(f'#   one sweep at D = 1200, {k}: {v:.1f} s', file=sys.stderr)
print(min(t, key=t.get))
PY
)
else CH=$CAND; fi
IFS=: read N O L <<< "$CH"; echo "== chosen: $N cores, omp $O, blas $L"
export B2_SCRATCH=$B/b2tmp; mkdir -p $B2_SCRATCH; cd $W/code
for MS in "700 0" "300 1"; do set -- $MS
  OMP_NUM_THREADS=64 /usr/bin/time -f "wall %e s, peak RSS %M KiB" $W/venv_b2/bin/python b2_su2_bench.py yc6_7rings.json $1 $2 64 $R/b2su2_M$1_S$2_t64.json 2>&1 | grep "Time elapsed\|wall\|{"; date
done
cd $B/code/bench/dmrg_gpu
for D in 1200 2400; do for nup in 30 31; do run paired_D${D}_Sz$((nup-30)) $N $O $L $D $nup; done; done
echo done; date
