#!/bin/bash
#SBATCH --job-name=dmrg-cpu64c
#SBATCH --partition=general-cpu
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --exclusive
#SBATCH --mem=400G
#SBATCH --time=06:00:00
#SBATCH --output=logs/cpu64c-%j.out
#SBATCH --error=logs/cpu64c-%j.out
# The 64-core comparison of again with the CPU engine of commit 5bcfef1 (layer solve
# re-orthogonalised with two matrix-vector products); asked by the coordinator 2026-11-24.  Same problem (60-spin
# YC6), same schedule (bench60.py host), same references, whole exclusive node.
#   1. pilot, D = 600 singlet: 8, 32, 64 library threads, BLAS on one thread (numpy and the library)
#   2. block2 SU(2) calibration points of this node (S = 0 at M = 700, S = 1 at M = 300, 64 threads), as in a test run
#   3. our engine with the fastest pilot setting: D = 600, 1200, 2400, S_z = 0 and 1 (D = 2400 of was 8 cores on a
#      shared node; here the whole node)
E=${EDC_ROOT}; B=$E/dmrg_cpu64; W=$E/kagome_gap; J=$SLURM_JOB_ID; R=$B/res/$J; mkdir -p $R; cd $B/code_5bcfef1/bench/dmrg_gpu
export PYTHONDONTWRITEBYTECODE=1 EDC_CACHE=$B/edc_cache_$J OMP_PROC_BIND=false
hostname; lscpu | grep -E "Model name|^CPU\(s\)"; date; grep -c "w -= (V\[:k\] @ w) @ V\[:k\]" ../../edc_dmrg.py
run() {  # run <name> <cores> <D> <nup>
  taskset -c 0-$(($2-1)) env EDC_DMRG_THREADS=$2 OMP_NUM_THREADS=$2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    /usr/bin/time -f "wall %e s, peak RSS %M KiB" $E/venv/bin/python bench60.py $3 host $4 0 $R/$1.json "$2 cores, omp $2, blas 1, engine 5bcfef1" 2>&1 | grep -E "wall|Traceback|Error|summary" | cut -c1-400 | sed "s/^/$1: /"
  date
}
echo "== pilot"; for n in 8 32 64; do run pilot_c${n}_Sz0 $n 600 30; done
N=$($E/venv/bin/python - $R <<'PY'
import sys, json, glob, re
t = {int(re.search(r'pilot_c(\d+)_', f).group(1)): json.load(open(f))['summary']['total_seconds'] for f in glob.glob(sys.argv[1] + '/pilot_c*_Sz0.json')}
print(min(t, key=t.get))
PY
); echo "== chosen: $N cores"
export B2_SCRATCH=$B/b2tmp; mkdir -p $B2_SCRATCH; cd $W/code
for MS in "700 0" "300 1"; do set -- $MS
  OMP_NUM_THREADS=64 /usr/bin/time -f "wall %e s, peak RSS %M KiB" $W/venv_b2/bin/python b2_su2_bench.py yc6_7rings.json $1 $2 64 $R/b2su2_M$1_S$2_t64.json 2>&1 | grep "Time elapsed\|wall\|{" | cut -c1-300; date
done
cd $B/code_5bcfef1/bench/dmrg_gpu
for D in 600 1200 2400; do for nup in 30 31; do run new_D${D}_Sz$((nup-30)) $N $D $nup; done; done
echo done; date
