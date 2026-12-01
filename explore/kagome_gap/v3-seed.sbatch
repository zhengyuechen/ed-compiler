#!/bin/bash
#SBATCH --job-name=kg-v3-seed
#SBATCH --partition=general-interactive
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=7
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/v3-len-%j.out
#SBATCH --error=logs/v3-len-%j.err
# Kagome DMRG project: YC6 with ring ends at two lengths, 60 spins (7 rings) and 96 spins (11 rings), frozen v3 (class DMRGGPU3).
# Lowest state of S_z = 0..3 in K = 0, 1 with the two profiles along the cylinder (layer S_z, energy steps).
# Seed check at 96 spins: S_z = 0, 1, K = 0, 1, D = 1200, seeds 1 and 2 (is the row-to-row bond pattern of the singlet the same from other starts?).
D=${EDC_ROOT}; W=$D/kagome_gap; V=$D/dmrg_gpu/v3; P=$D/venv/bin/python; J=$SLURM_JOB_ID
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 EDC_CACHE=$D/dmrg_gpu/edc_cache CUPY_CACHE_DIR=$D/cupy_cache
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > $W/logs/v3-len-$J.smi & S=$!
cd $W/code
T="/usr/bin/time -f host_peak_KiB=%M"
$T $P v3_profile.py $V 11 3 1200 1,2 $W/out/v3p_yc6_96_D1200_seeds_$J.json sz=0,1; echo "exit $?"; date
kill $S; echo "peak device memory by nvidia-smi: $(sort -n $W/logs/v3-len-$J.smi | tail -1) MiB"
