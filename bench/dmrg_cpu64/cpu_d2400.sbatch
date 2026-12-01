#!/bin/bash
#SBATCH --job-name=dmrg-cpu2400
#SBATCH --partition=general-cpu
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=48G
#SBATCH --time=10:00:00
#SBATCH --output=logs/cpu2400-%j.out
#SBATCH --error=logs/cpu2400-%j.out
# Our CPU layer DMRG at D = 2400, one sector per job, on the number of cores given at submission (sbatch -c N; the pilot
# of a test run found no gain beyond 8 cores at D = 600).  NOT an exclusive node: other users' jobs share it, so the
# times are an upper estimate of what the same cores give on an empty node.  Every sweep goes to <out>.sweeps at once.
#   sbatch -c 8 --export=ALL,NUP=30 cpu_d2400.sbatch
E=${EDC_ROOT}; B=$E/dmrg_cpu64; J=$SLURM_JOB_ID; R=$B/res/d2400; mkdir -p $R; cd $B/code/bench/dmrg_gpu; n=$SLURM_CPUS_PER_TASK
export PYTHONDONTWRITEBYTECODE=1 EDC_CACHE=$B/edc_cache_$J OMP_PROC_BIND=false EDC_DMRG_THREADS=$n OMP_NUM_THREADS=$n OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
hostname; lscpu | grep "Model name"; date
/usr/bin/time -f "wall %e s, peak RSS %M KiB" $E/venv/bin/python bench60.py 2400 host $NUP 0 $R/paired_D2400_Sz$((NUP-30))_c${n}_$J.json "$n cores (shared node), omp $n, blas 1" 2>&1 | grep -E "wall|Traceback|Error"
date
