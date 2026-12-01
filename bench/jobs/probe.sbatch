#!/bin/bash
#SBATCH --job-name=pb
#SBATCH --partition=general-gpu,general-short
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=96G
#SBATCH --time=00:30:00
#SBATCH --output=logs/probe-%x-%j.out
#SBATCH --error=logs/probe-%x-%j.err
# usage: sbatch --job-name=pb-<name> probe.sbatch <out name | test> <probe_run.py arguments>   (symmetric engine, one H100)
cd ${EDC_ROOT}/code_probe
export PYTHONDONTWRITEBYTECODE=1 CUPY_CACHE_DIR=${EDC_ROOT}/cupy_cache EDC_CACHE=${EDC_ROOT}/edc_cache OMP_NUM_THREADS=8
out=$1; shift; t0=$(date +%s)
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
if [ "$out" = test ]; then
  PROBE_DEVICE=gpu ../venv/bin/python test_probe.py
else
  ../venv/bin/python bench/probe_run.py ${EDC_ROOT}/results/probe/$out "$@"
fi
echo "$out exit $? wall $(($(date +%s)-t0)) s"
