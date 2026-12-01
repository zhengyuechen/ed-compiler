#!/bin/bash
#SBATCH --job-name=kg-132sv
#SBATCH --partition=general-interactive
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=7
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/kg-132sv-%j.out
#SBATCH --error=logs/kg-132sv-%j.err
# Kagome gap: YC6 132 spins, D = 1200, K = 0: the left-heavy (seed 0), right-heavy (start B) and symmetric (seed 2)
# triplets and the singlets, saved with edc_dmrg_state for the even/odd test of the mirror pair (needs the second-state
# search or mixed matrix elements).
D=${EDC_ROOT}; W=$D/kagome_gap; V=$D/dmrg_gpu/v3r-state; P=$D/venv/bin/python; J=$SLURM_JOB_ID; O=$W/out; ST=$W/states
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 EDC_CACHE=$D/dmrg_gpu/edc_cache CUPY_CACHE_DIR=$D/cupy_cache
mkdir -p $ST; hostname; nvidia-smi --query-gpu=uuid,name,memory.total --format=csv,noheader; cat $V/FROZEN_AT; md5sum $W/code/profiles.py $W/code/kg_run2.py; date
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > $W/logs/kg-132sv-$J.smi & S=$!
smi() { echo "device memory so far (nvidia-smi peak): $(sort -n $W/logs/kg-132sv-$J.smi | tail -1) MiB"; : > $W/logs/kg-132sv-$J.smi; date; }
cd $W/code; R="$P kg_run2.py $V"; C="close=10 save=$ST"
$R 15 3 1200 $O/yc6_132_D1200_saved_t_$J.json sz=1 K=0 seeds=0,2 $C; echo "exit $?"
$R 15 3 1200 $O/yc6_132_D1200_saved_tB_$J.json sz=1 K=0 start=B $C; echo "exit $?"
$R 15 3 1200 $O/yc6_132_D1200_saved_s_$J.json sz=0 K=0,1 $C; echo "exit $?"; smi
kill $S; du -sh $ST
