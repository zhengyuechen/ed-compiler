#!/bin/bash
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out
# Stage 6: half-period translation T2^2 of (j, k) states via conversion to (S_z, k) and the mirror tool; 24-site torus against ED.
D=${EDC_ROOT}; W=$D/kagome_gap; T=$W/code/phys/su2repo; P=$D/venv/bin/python
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK PYTHONDONTWRITEBYTECODE=1 EDC_CACHE=$D/dmrg_gpu/edc_cache_cpu EDC_DMRG_THREADS=$SLURM_CPUS_PER_TASK
cd $W/out/s6su2; hostname; date
$P $T/explore/kagome_gap/torus/su2_to_u1.py ${ARGS:-check24}; date
[ -z "$ARGS" ] && cd $T/explore/kagome_gap/torus && $P ed_small.py 2,0,0,4 $W/out/s6su2/ed24.json nev=16; date
