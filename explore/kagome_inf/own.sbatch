#!/bin/bash
#SBATCH --account=<your-account>
#SBATCH --partition=general-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out
# Uniform (infinite-cylinder) code of the layer engine: runs the lines of the command file $CMD.
# Variables for the lines: $P python, $C this code folder, $V engine folder (host engine edc_dmrg.py), $O output folder, $J job id.
D=${EDC_ROOT}; W=$D/kagome_inf; C=$W/code; V=$D/dmrg_gpu/code; P=$D/venv/bin/python; J=$SLURM_JOB_ID; O=$W/out; mkdir -p $O $W/logs $W/edc_cache
T=${SLURM_CPUS_PER_TASK:-8}; export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 EDC_CACHE=$W/edc_cache EDC_DMRG_THREADS=$T OMP_NUM_THREADS=$T OPENBLAS_NUM_THREADS=$T MKL_NUM_THREADS=$T
hostname; lscpu | grep "Model name"; echo "commands: $CMD"; date
mapfile -t LINES < $CMD
for line in "${LINES[@]}"; do
  [ -z "$line" ] && continue; [[ "$line" == \#* ]] && continue
  echo "== $line"; eval "$line"; echo "exit $? | $(date)"
done
