#!/bin/bash
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out
# Uniform (infinite-cylinder) code of the layer engine on one H100: runs the lines of $CMD.
# Engine copy synced from the repository into kagome_inf/engine (never the frozen dmrg_gpu folders).
# Variables for the lines: $P python, $E engine folder, $C explore/kagome_inf inside it, $O output folder, $J job id.
D=${EDC_ROOT}; W=$D/kagome_inf; E=$W/engine; C=$E/explore/kagome_inf; P=$D/venv/bin/python; J=$SLURM_JOB_ID; O=$W/out; mkdir -p $O $W/logs $W/edc_cache
T=${SLURM_CPUS_PER_TASK:-8}; export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 EDC_CACHE=$W/edc_cache CUPY_CACHE_DIR=$D/cupy_cache EDC_DMRG_THREADS=$T OMP_NUM_THREADS=$T OPENBLAS_NUM_THREADS=$T
hostname; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; echo "commands: $CMD"; date
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > $W/logs/$SLURM_JOB_NAME-$J.smi & SMI=$!
mapfile -t LINES < $CMD
for line in "${LINES[@]}"; do
  [ -z "$line" ] && continue; [[ "$line" == \#* ]] && continue
  echo "== $line"; eval "$line"; echo "exit $? | device memory peak so far $(sort -n $W/logs/$SLURM_JOB_NAME-$J.smi | tail -1) MiB | $(date)"
done
kill $SMI 2>/dev/null
