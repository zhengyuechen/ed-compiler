#!/bin/bash
#SBATCH --account=<your-account>
#SBATCH --partition=general-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out
# Reference excitations with TeNPy: runs the lines of $CMD; $P python of the TeNPy environment, $C code, $O output, $J job id.
D=${EDC_ROOT}; W=$D/kagome_inf; C=$W/code; O=$W/out; P=$D/venv_tenpy/bin/python; J=$SLURM_JOB_ID; T=${SLURM_CPUS_PER_TASK:-8}
export OMP_NUM_THREADS=$T OPENBLAS_NUM_THREADS=$T MKL_NUM_THREADS=$T PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
hostname; date; mapfile -t LINES < $CMD
for line in "${LINES[@]}"; do
  [ -z "$line" ] && continue; [[ "$line" == \#* ]] && continue
  echo "== $line"; eval "$line"; echo "exit $? | $(date)"
done
