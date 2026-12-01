#!/bin/bash
#SBATCH --job-name=edc-glay-real2
#SBATCH --partition=general-gpu,general-short
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=200G
#SBATCH --time=00:30:00
#SBATCH --output=logs/glay-real2-%j.out
#SBATCH --error=logs/glay-real2-%j.err
# Complex blocks in their real form: tests, then the kagome-36 block of 358,245,470 complex states (J2 = 0.12,
# N_up 19, block 0) as a complex block and in its real form on the same card, same precision: set-up, one product, the
# four lowest levels (tol 1e-11), device memory (pool of the process, and the peak seen by nvidia-smi every 0.2 s).
D=${EDC_ROOT}
cd $D/code_sub
export PYTHONDONTWRITEBYTECODE=1 CUPY_CACHE_DIR=$D/cupy_cache OMP_NUM_THREADS=8 EDC_CACHE=$D/edc_cache
hostname; nvidia-smi -L; date
P=$D/venv/bin/python
# single precision after the level-merging fix: complex and real form, with and without tables
run () {
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 200 > $D/logs/glay-real2-$SLURM_JOB_ID.smi & S=$!
  /usr/bin/time -f "wall %e s" $P explore/glayout/bench_engine.py kagome 2,2,-2,4 1,0.12 19:0:check nosub tol=1e-11 nev=4 "$@"; echo "exit $?"
  kill $S; sleep 0.5; echo "args: $@ ; peak device memory by nvidia-smi: $(sort -n $D/logs/glay-real2-$SLURM_JOB_ID.smi | tail -1) MiB"; date
}
run prec=fp32
run prec=fp32 real
run prec=fp32 fold=none
run prec=fp32 fold=none real
