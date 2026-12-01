#!/bin/bash
#SBATCH --job-name=kg-yc8
#SBATCH --partition=general-interactive
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=7
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=64G
#SBATCH --time=05:00:00
#SBATCH --output=logs/kg-yc8-%j.out
#SBATCH --error=logs/kg-yc8-%j.err
# Kagome gap (step 2), frozen v3r-state (engine = v3, record of every solve, save of states).  YC8 with ring ends at
# two lengths, 56 spins (5 rings) and 104 spins (9 rings).  Closing sweeps until no solve ends above tolerance (close=10).
# (a) 56 spins D = 1200: S_z = 0, 1, 2 in K = 0, 1, 2.  (b) 56 spins D = 2400: S_z = 0, 1 in K = 0, 1, 2.
# (c) 56 spins D = 2400 from the two patterned starts: S_z = 0 K = 0, S_z = 1 K = 0, 1 (the lowest triplet of the
# 56-spin test at D = 800 is at K = 1).  (d) YC6 96 spins D = 1200: the three triplets
# of seeds 0, 1, 2 and the singlet, saved for the second-state search.  (e) 104 spins D = 1200: S_z = 0, 1 in
# K = 0, 1, 2; D = 2400: S_z = 0 K = 0 and S_z = 1 K = 0, 1 from the random start; patterned starts for S_z = 0 K = 0 and S_z = 1 K = 1.
D=${EDC_ROOT}; W=$D/kagome_gap; V=$D/dmrg_gpu/v3r-state; P=$D/venv/bin/python; J=$SLURM_JOB_ID; O=$W/out; ST=$W/states
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 EDC_CACHE=$D/dmrg_gpu/edc_cache CUPY_CACHE_DIR=$D/cupy_cache
mkdir -p $ST; hostname; nvidia-smi --query-gpu=uuid,name,memory.total --format=csv,noheader; cat $V/FROZEN_AT; md5sum $W/code/profiles.py $W/code/kg_run2.py; date
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > $W/logs/kg-yc8-$J.smi & S=$!
smi() { echo "device memory so far (nvidia-smi peak): $(sort -n $W/logs/kg-yc8-$J.smi | tail -1) MiB"; : > $W/logs/kg-yc8-$J.smi; date; }
cd $W/code; R="$P kg_run2.py $V"; C="close=10 save=$ST"
$R 5 4 1200 $O/yc8_56_D1200_$J.json sz=0,1,2 K=0,1,2 $C; echo "exit $?"; smi
$R 5 4 2400 $O/yc8_56_D2400_$J.json sz=0,1 K=0,1,2 $C; echo "exit $?"; smi
for X in A B; do $R 5 4 2400 $O/yc8_56_D2400_start${X}_s_$J.json sz=0 K=0 start=$X $C; echo "exit $?"; $R 5 4 2400 $O/yc8_56_D2400_start${X}_t_$J.json sz=1 K=0,1 start=$X $C; echo "exit $?"; done; smi
$R 11 3 1200 $O/yc6_96_D1200_saved_$J.json sz=1 K=0 seeds=0,1,2 $C; echo "exit $?"
$R 11 3 1200 $O/yc6_96_D1200_saved0_$J.json sz=0 K=0,1 $C; echo "exit $?"; smi
$R 9 4 1200 $O/yc8_104_D1200_$J.json sz=0,1 K=0,1,2 $C; echo "exit $?"; smi
$R 9 4 2400 $O/yc8_104_D2400_s_$J.json sz=0 K=0 $C; echo "exit $?"; $R 9 4 2400 $O/yc8_104_D2400_t_$J.json sz=1 K=0,1 $C; echo "exit $?"; smi
for X in A B; do $R 9 4 2400 $O/yc8_104_D2400_start${X}_s_$J.json sz=0 K=0 start=$X $C; echo "exit $?"; $R 9 4 2400 $O/yc8_104_D2400_start${X}_t_$J.json sz=1 K=1 start=$X $C; echo "exit $?"; done; smi
kill $S; du -sh $ST
