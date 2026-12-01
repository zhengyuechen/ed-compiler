#!/bin/bash
#SBATCH --job-name=dmrg-levels-cpu
#SBATCH --partition=general-cpu
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --exclusive
#SBATCH --mem=400G
#SBATCH --time=05:00:00
#SBATCH --output=logs/cpu-%j.out
#SBATCH --error=logs/cpu-%j.out
# CPU engine against GPU v3 at three levels on the same saved input, the CPU half: a whole 64-core node
# (as a test run).  The chosen configuration of that job (32 library threads on cores 0-31, BLAS on one thread) runs all
# three levels on every case; 64, 8 and 1 threads run level 1 (one product per layer) on the S_z = 0 cases.
E=${EDC_ROOT}; B=$E/dmrg_levels; S=$B/states; R=$B/res; cd $B/code/bench/dmrg_levels
export PYTHONDONTWRITEBYTECODE=1 EDC_CACHE=$B/edc_cache_cpu_$SLURM_JOB_ID OMP_PROC_BIND=false
hostname; lscpu | grep -E "Model name|^CPU\(s\)"; date
run() {  # run <case> <cores> <levels>
  echo "== $1, $2 cores, levels $3"
  taskset -c 0-$(($2-1)) env EDC_DMRG_THREADS=$2 OMP_NUM_THREADS=$2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 $E/venv/bin/python levels.py run host $S/$1.state.npz $S/$1.pass.npz $R/host_c$2_$1.json $3; date
}
for D in ${DS:-1200 2400}; do
  for z in 0 1; do [ -f $S/D${D}_Sz$z.pass.npz ] && run D${D}_Sz$z 32 123; done
  for n in 64 8 1; do [ -f $S/D${D}_Sz0.pass.npz ] && run D${D}_Sz0 $n 1; done
done
echo done
