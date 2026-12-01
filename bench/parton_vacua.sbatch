#!/bin/bash
#SBATCH --account=<your-account>
#SBATCH --partition=general-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --job-name=parton-vacua
#SBATCH --output=parton-vacua-%j.out
#SBATCH --error=parton-vacua-%j.err
set -euo pipefail
: "${TREE:?Set TREE to the ed-compiler tree path}"
export CUPY_CACHE_DIR=${EDC_ROOT}/cupy_cache
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=1
cd "$TREE"
(while true; do nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv; sleep 10; done > "parton-vacua-${SLURM_JOB_ID}-gpu.csv" 2>&1) &
sampler=$!
trap 'kill "$sampler" 2>/dev/null || true' EXIT
python=${EDC_ROOT}/venv/bin/python
"$python" edc_parton.py vacua 1,2 -3,2 device=gpu "out=parton-vacua-24-${SLURM_JOB_ID}.json"
"$python" edc_parton.py vacua 2,1 -2,4 device=gpu "out=parton-vacua-30-${SLURM_JOB_ID}.json"
