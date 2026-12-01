#!/bin/bash
#SBATCH --job-name=dmrg-levels-cpu2
#SBATCH --partition=general-cpu
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --exclusive
#SBATCH --mem=400G
#SBATCH --time=04:00:00
#SBATCH --output=logs/cpu2-%j.out
#SBATCH --error=logs/cpu2-%j.out
# Follow-up of cpu.sbatch: the host engine with the Lanczos loop of the GPU back end (host2.py), levels 2 and 3
# on the same files, 32 library threads on cores 0-31 as before.  numpy's BLAS (the Lanczos arithmetic) on 32 threads for
# every case; on 1 and 8 threads for D = 1200, S_z = 0 (how much is the matrix form, how much the threads).
E=${EDC_ROOT}; B=$E/dmrg_levels; S=$B/states; R=$B/res; cd $B/code/bench/dmrg_levels
export PYTHONDONTWRITEBYTECODE=1 EDC_CACHE=$B/edc_cache_cpu_$SLURM_JOB_ID OMP_PROC_BIND=false
hostname; lscpu | grep -E "Model name|^CPU\(s\)"; date
run() {  # run <case> <numpy BLAS threads> <levels>
  echo "== $1, host2, 32 cores, numpy BLAS $2, levels $3"
  taskset -c 0-31 env EDC_DMRG_THREADS=32 OMP_NUM_THREADS=32 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMPY_BLAS_THREADS=$2 $E/venv/bin/python levels.py run host2 $S/$1.state.npz $S/$1.pass.npz $R/host2_b$2_$1.json $3; date
}
run D1200_Sz0 32 23; run D1200_Sz0 1 2; run D1200_Sz0 8 2; run D1200_Sz1 32 23; run D2400_Sz0 32 23; run D2400_Sz1 32 23
echo done
