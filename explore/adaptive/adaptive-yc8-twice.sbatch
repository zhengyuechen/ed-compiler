#!/bin/bash
#SBATCH --job-name=kg-adaptive2
#SBATCH --partition=general-gpu
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=7
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/adaptive2-%j.out
#SBATCH --error=logs/adaptive2-%j.out
# H100 adaptive line, second step: a test run showed that a second standard ladder from the stopped state
# gains 2e-5 in about 55 s, while the closing sweeps of the first pass take 52-72 s for 3e-6.  Schedule tested here: the
# standard ladder twice in a row, then the same closing (2 sweeps + rule close=10).  YC8 56 spins, D = 2400: the gap pair
# (random seed 0, pattern B) and the two sectors where the production rule did not converge in a test run (S_z = 0 K = 1,
# S_z = 1 K = 2, random seed 0).  False-stop check: the full ladder once more (continue=1).
E=${EDC_ROOT}; V=$E/dmrg_gpu/v3r-state; KG=$E/kagome_gap/code; W=$E/kagome_gap/adaptive; P=$E/venv/bin/python; J=$SLURM_JOB_ID
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 EDC_CACHE=$E/dmrg_gpu/edc_cache CUPY_CACHE_DIR=$E/cupy_cache
mkdir -p $W/out $W/states/$J; hostname; nvidia-smi --query-gpu=uuid,name,memory.total --format=csv,noheader; cat $V/FROZEN_AT; md5sum $KG/profiles.py $W/adaptive_h100.py; date
R="$P $W/adaptive_h100.py $V $KG"; L2=1e-2,1e-2,1e-3,1e-3,1e-4,1e-5,1e-6,1e-2,1e-2,1e-3,1e-3,1e-4,1e-5,1e-6
for T in "random 0 0" "random 1 1" "B 0 0" "B 1 1" "random 0 1" "random 1 2"; do set -- $T
  $R 5 4 2400 $W/out/yc8_56_D2400_twice_$1_Sz$2K$3_$J.json sz=$2 K=$3 start=$1 seed=0 ladder=$L2 continue=1 save=$W/states/$J; echo "exit $?"; date
done
du -sh $W/states/$J
