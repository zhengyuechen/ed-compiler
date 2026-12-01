#!/bin/bash
#SBATCH --job-name=kg-v1-60
#SBATCH --partition=general-interactive
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=60G
#SBATCH --time=02:00:00
#SBATCH --output=logs/v1-60-%j.out
#SBATCH --error=logs/v1-60-%j.err
# Kagome DMRG project, production on the frozen v1: (1) the 18-spin check against ED; (2) 60-spin YC6 (7 rings, ring
# ends), S_z = 0 and 1, K = 0 and 1, D = 1200, seeds 0 and 1 (seed effect at fixed D); (3) the same at D = 2400, seed 0.
D=${EDC_ROOT}; W=$D/kagome_gap; V=$D/dmrg_gpu/v1; P=$D/venv/bin/python; J=$SLURM_JOB_ID
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 EDC_CACHE=$D/dmrg_gpu/edc_cache CUPY_CACHE_DIR=$D/cupy_cache
hostname; nvidia-smi --query-gpu=uuid,name,memory.total --format=csv,noheader; cat $V/FROZEN_AT; date
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > $W/logs/v1-60-$J.smi & S=$!
cd $V/bench/dmrg_gpu && $P check_small.py $W/out/v1_check18_$J.json gpu1 2>&1 | tail -8; echo "exit $?"; date
cd $W/code
$P v1_sectors.py $V 7 3 1200 0,1 $W/out/v1_yc6_60_D1200_$J.json; echo "exit $?"; date
$P v1_sectors.py $V 7 3 2400 0 $W/out/v1_yc6_60_D2400_$J.json; echo "exit $?"; date
kill $S; echo "peak device memory by nvidia-smi: $(sort -n $W/logs/v1-60-$J.smi | tail -1) MiB"
