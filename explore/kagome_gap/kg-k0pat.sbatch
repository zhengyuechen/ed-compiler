#!/bin/bash
#SBATCH --job-name=kg-k0pat
#SBATCH --partition=general-interactive
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=7
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/kg-k0pat-%j.out
#SBATCH --error=logs/kg-k0pat-%j.err
# Kagome gap (state identification at YC8 104 spins): the K = 0 triplet from the two patterned starts A and B,
# D = 2400, frozen v3r-state, closing sweeps until no solve above tolerance (at most 10), states saved; so that K = 0 and
# K = 1 are compared with the same kinds of start.
D=${EDC_ROOT}; W=$D/kagome_gap; V=$D/dmrg_gpu/v3r-state; P=$D/venv/bin/python; J=$SLURM_JOB_ID; O=$W/out; ST=$W/states
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 EDC_CACHE=$D/dmrg_gpu/edc_cache CUPY_CACHE_DIR=$D/cupy_cache
mkdir -p $ST; hostname; nvidia-smi --query-gpu=uuid,name,memory.total --format=csv,noheader; cat $V/FROZEN_AT; md5sum $W/code/profiles.py $W/code/kg_run2.py; date
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > $W/logs/kg-k0pat-$J.smi & S=$!
smi() { echo "device memory so far (nvidia-smi peak): $(sort -n $W/logs/kg-k0pat-$J.smi | tail -1) MiB"; : > $W/logs/kg-k0pat-$J.smi; date; }
cd $W/code; R="$P kg_run2.py $V"; C="close=10 save=$ST"
for X in A B; do $R 9 4 2400 $O/yc8_104_D2400_start${X}_t0_$J.json sz=1 K=0 start=$X $C; echo "exit $?"; done; smi
kill $S; du -sh $ST
