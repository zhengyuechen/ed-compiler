#!/bin/bash
#SBATCH --job-name=kg-v1-len
#SBATCH --partition=general-interactive
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=7
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=64G
#SBATCH --time=03:30:00
#SBATCH --output=logs/v1-len-%j.out
#SBATCH --error=logs/v1-len-%j.err
# Kagome DMRG project: YC6 with ring ends at two lengths, 60 spins (7 rings) and 96 spins (11 rings), frozen v1.
# Lowest state of S_z = 0..3 in K = 0, 1 with the two profiles along the cylinder (layer S_z, energy steps).
# (1) 60 spins D = 1200; (2) 96 spins D = 1200; (3) 96 spins D = 2400, S_z = 0, 1; (4) 60 spins D = 2400, S_z = 0, 1, 2.
D=${EDC_ROOT}; W=$D/kagome_gap; V=$D/dmrg_gpu/v1; P=$D/venv/bin/python; J=$SLURM_JOB_ID
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 EDC_CACHE=$D/dmrg_gpu/edc_cache CUPY_CACHE_DIR=$D/cupy_cache
hostname; nvidia-smi --query-gpu=uuid,name,memory.total --format=csv,noheader; cat $V/FROZEN_AT; md5sum $W/code/profiles.py $W/code/v1_profile.py; date
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > $W/logs/v1-len-$J.smi & S=$!
cd $W/code
T="/usr/bin/time -f host_peak_KiB=%M"
$T $P v1_profile.py $V 7 3 1200 0 $W/out/v1p_yc6_60_D1200_$J.json sz=0,1,2,3; echo "exit $?"; date
$T $P v1_profile.py $V 11 3 1200 0 $W/out/v1p_yc6_96_D1200_$J.json sz=0,1,2,3; echo "exit $?"; date
$T $P v1_profile.py $V 11 3 2400 0 $W/out/v1p_yc6_96_D2400_$J.json sz=0,1; echo "exit $?"; date
$T $P v1_profile.py $V 7 3 2400 0 $W/out/v1p_yc6_60_D2400_$J.json sz=0,1,2; echo "exit $?"; date
kill $S; echo "peak device memory by nvidia-smi: $(sort -n $W/logs/v1-len-$J.smi | tail -1) MiB"
