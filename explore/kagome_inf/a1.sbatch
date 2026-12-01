#!/bin/bash
#SBATCH --account=<your-account>
#SBATCH --partition=general-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out
# A1: one H100, the same excitation scan with residuals='estimate' and with 'true'.
# Own engine copy ($E = kagome_inf/a1_engine) so a running or queued job of another branch keeps using kagome_inf/engine.
# Variables for the lines of $CMD: $P python, $E engine folder, $C explore/kagome_inf inside it, $O output folder, $J job id.
D=${EDC_ROOT}; W=$D/kagome_inf; E=$W/a1_engine; C=$E/explore/kagome_inf; P=$D/venv/bin/python; J=$SLURM_JOB_ID; O=$W/out; mkdir -p $O $W/logs $W/a1_edc_cache
T=${SLURM_CPUS_PER_TASK:-8}; export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 EDC_CACHE=$W/a1_edc_cache CUPY_CACHE_DIR=$D/cupy_cache EDC_DMRG_THREADS=$T OMP_NUM_THREADS=$T OPENBLAS_NUM_THREADS=$T
hostname; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; echo "commands: $CMD"; date
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > $W/logs/$SLURM_JOB_NAME-$J.smi & SMI=$!
mapfile -t LINES < $CMD
for line in "${LINES[@]}"; do
  [ -z "$line" ] && continue; [[ "$line" == \#* ]] && continue
  echo "== $line"; eval "$line"; echo "exit $? | device memory peak so far $(sort -n $W/logs/$SLURM_JOB_NAME-$J.smi | tail -1) MiB | $(date)"
done
kill $SMI 2>/dev/null
