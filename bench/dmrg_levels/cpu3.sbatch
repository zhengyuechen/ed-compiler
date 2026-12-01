#!/bin/bash
#SBATCH --job-name=dmrg-levels-cpu3
#SBATCH --partition=general-cpu
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --exclusive
#SBATCH --mem=400G
#SBATCH --time=02:00:00
#SBATCH --output=logs/cpu3-%j.out
#SBATCH --error=logs/cpu3-%j.out
# Second follow-up: a test run ran levels 2 and 3 of host2.py with numpy's BLAS on 32 threads, which share
# cores 0-31 with the library's 32 OpenMP threads; the solves then took 45 s (D = 1200) against 26 s with numpy's BLAS on
# 1 or 8 threads, and the moves (numpy SVDs) slowed 3-4 times.  Here levels 2 and 3 again with numpy's BLAS on 1 thread.
E=${EDC_ROOT}; B=$E/dmrg_levels; S=$B/states; R=$B/res; cd $B/code/bench/dmrg_levels
export PYTHONDONTWRITEBYTECODE=1 EDC_CACHE=$B/edc_cache_cpu_$SLURM_JOB_ID OMP_PROC_BIND=false
hostname; lscpu | grep -E "Model name|^CPU\(s\)"; date
run() {  # run <case> <numpy BLAS threads> <levels>
  echo "== $1, host2, 32 cores, numpy BLAS $2, levels $3"
  taskset -c 0-31 env EDC_DMRG_THREADS=32 OMP_NUM_THREADS=32 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMPY_BLAS_THREADS=$2 $E/venv/bin/python levels.py run host2 $S/$1.state.npz $S/$1.pass.npz $R/host2_b$2_$1.json $3; date
}
for c in D1200_Sz0 D1200_Sz1 D2400_Sz0 D2400_Sz1; do run $c 1 23; done
echo done
