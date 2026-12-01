#!/bin/bash
#SBATCH --job-name=dmrg-cpu64
#SBATCH --partition=general-cpu
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --exclusive
#SBATCH --mem=400G
#SBATCH --time=06:00:00
#SBATCH --output=logs/cpu64-%j.out
#SBATCH --error=logs/cpu64-%j.out
# Our CPU layer DMRG (edc_dmrg.py, labels (S_z, k)) on a whole 64-core node, 60-spin YC6 (7 rings, 114 bonds), K = 0.
#   step 1, pilot:  D = 600, S_z = 0 and 1, on 8 / 32 / 64 cores (taskset), two ways of using the cores:
#                   omp  = the library's OpenMP loop over labels (EDC_DMRG_THREADS = n), BLAS on one thread
#                   blas = one library thread, BLAS/LAPACK on n threads (products and the SVDs of the moves)
#                   and one mixed run on 64 cores (8 x 8)
#   step 2, paired: the faster way on 64 cores at D = 1200 and 2400, and on the same node block2 SU(2) with 64 threads
#                   (S = 0 at 700 multiplets, S = 1 at 300: a sample to tie this node to a test run, which ran the
#                   whole block2 ladder on the same CPU model)
E=${EDC_ROOT}; B=$E/dmrg_cpu64; W=$E/kagome_gap; J=$SLURM_JOB_ID; R=$B/res/$J; mkdir -p $R; cd $B/code/bench/dmrg_gpu
export PYTHONDONTWRITEBYTECODE=1 EDC_CACHE=$B/edc_cache_$J OMP_PROC_BIND=false
hostname; lscpu | grep -E "Model name|^CPU\(s\)|Thread|Socket"; date
run() {  # run <name> <cores> <omp threads> <blas threads> <D> <nup>
  taskset -c 0-$(($2-1)) env EDC_DMRG_THREADS=$3 OMP_NUM_THREADS=$3 OPENBLAS_NUM_THREADS=$4 MKL_NUM_THREADS=$4 \
    /usr/bin/time -f "wall %e s, peak RSS %M KiB" $E/venv/bin/python bench60.py $5 host $6 0 $R/$1.json "$2 cores, omp $3, blas $4" 2>&1 | grep -E "^summary|wall|Traceback|Error" | cut -c1-600
  date
}
$E/venv/bin/python -c "import edc; print('compiler', edc.CC)" 2>/dev/null
echo "== pilot"
for n in 8 32 64; do for nup in 30 31; do
  run pilot_omp_c${n}_Sz$((nup-30)) $n $n 1 600 $nup
  run pilot_blas_c${n}_Sz$((nup-30)) $n 1 $n 600 $nup
done; done
run pilot_mixed_c64_Sz0 64 8 8 600 30
best=$($E/venv/bin/python - $R <<'PY'
import sys, json, glob
t = {w: json.load(open(f'{sys.argv[1]}/pilot_{w}_c64_Sz0.json'))['summary']['total_seconds'] for w in ('omp', 'blas', 'mixed')}
print(min(t, key=t.get))
PY
)
case $best in omp) O=64; L=1;; blas) O=1; L=64;; *) O=8; L=8;; esac
echo "== paired: fastest way on 64 cores at D = 600, S_z = 0: $best (omp $O, blas $L)"
for nup in 30 31; do run paired_D1200_Sz$((nup-30)) 64 $O $L 1200 $nup; done
export B2_SCRATCH=$B/b2tmp; mkdir -p $B2_SCRATCH; cd $W/code
for MS in "700 0" "300 1"; do set -- $MS
  OMP_NUM_THREADS=64 /usr/bin/time -f "wall %e s, peak RSS %M KiB" $W/venv_b2/bin/python b2_su2_bench.py yc6_7rings.json $1 $2 64 $R/b2su2_M$1_S$2_t64.json 2>&1 | grep "Time elapsed\|wall\|{"; date
done
cd $B/code/bench/dmrg_gpu
for nup in 30 31; do run paired_D2400_Sz$((nup-30)) 64 $O $L 2400 $nup; done
echo done; date
