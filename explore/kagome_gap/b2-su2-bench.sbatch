#!/bin/bash
#SBATCH --job-name=kg-b2-su2
#SBATCH --partition=general-cpu
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --exclusive
#SBATCH --mem=400G
#SBATCH --time=08:00:00
#SBATCH --output=logs/b2-su2-%j.out
#SBATCH --error=logs/b2-su2-%j.err
# block2 SU(2) on a whole CPU node (64 cores), 60-spin YC6 (7 rings, ring ends), S = 0 and S = 1, a ladder of
# multiplet numbers; the sweep log (energy, time per sweep) gives the time to each error.  Then 8 threads (the cores of
# the GPU job) at the multiplet number that reaches 1e-4.
D=${EDC_ROOT}; W=$D/kagome_gap; P=$W/venv_b2/bin/python; J=$SLURM_JOB_ID; cd $W/code
export B2_SCRATCH=$W/b2tmp; hostname; lscpu | grep "Model name"; date
for M in 300 500 700 1000 1400; do for S in 0 1; do
  OMP_NUM_THREADS=64 /usr/bin/time -f "wall %e s, peak RSS %M KiB" $P b2_su2_bench.py yc6_7rings.json $M $S 64 $W/out/b2su2_60_M${M}_S${S}_t64_$J.json 2>&1 | grep -v "^ *$" | grep "Sweep\|Time elapsed\|wall\|{"; date
done; done
for S in 0 1; do OMP_NUM_THREADS=8 /usr/bin/time -f "wall %e s, peak RSS %M KiB" $P b2_su2_bench.py yc6_7rings.json 700 $S 8 $W/out/b2su2_60_M700_S${S}_t8_$J.json 2>&1 | grep "Time elapsed\|wall\|{"; date; done
