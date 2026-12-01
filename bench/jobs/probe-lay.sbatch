#!/bin/bash
#SBATCH --job-name=pb-lay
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
# usage: sbatch --job-name=pb-<name> probe-lay.sbatch <script in bench/> <arguments>   (code snapshot code_probe2, one H100)
cd ${EDC_ROOT}/code_probe2
export PYTHONDONTWRITEBYTECODE=1 CUPY_CACHE_DIR=${EDC_ROOT}/cupy_cache EDC_CACHE=${EDC_ROOT}/edc_cache OMP_NUM_THREADS=8
s=$1; shift; t0=$(date +%s)
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
../venv/bin/python bench/$s "$@"
echo "$s exit $? wall $(($(date +%s)-t0)) s"
