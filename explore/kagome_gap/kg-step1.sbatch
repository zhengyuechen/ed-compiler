#!/bin/bash
#SBATCH --job-name=kg-step1
#SBATCH --partition=general-interactive
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=7
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=64G
#SBATCH --time=03:30:00
#SBATCH --output=logs/kg-step1-%j.out
#SBATCH --error=logs/kg-step1-%j.err
# Kagome gap, frozen v3.  (0) v3 against ED, 24 spins.  (1) YC8 short cylinders: 32 spins (3 rings; ED reference
# E0 -14.3968464, E1 -14.2397261) and 56 spins (5 rings) at D = 400, 800: memory, time, convergence; S_z = 0, 1, K = 0, 1, 2.
# (1b) YC6 132 spins, the asymmetric lowest triplet again from other starts: random seeds 1, 2 and the two patterned
# starts A, B (with their singlets), D = 1200, K = 0.
# (2) YC6 60 spins, end-bond perturbations +-0.05 on the end-ring bonds and on the bonds next to them, D = 1200.
# (3) YC6 rows of bonds for the figure: 60 and 96 spins D = 2400, 132 spins D = 1700, S_z = 0, 1, K = 0, 1.
D=${EDC_ROOT}; W=$D/kagome_gap; V=$D/dmrg_gpu/v3; P=$D/venv/bin/python; J=$SLURM_JOB_ID; O=$W/out
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 EDC_CACHE=$D/dmrg_gpu/edc_cache CUPY_CACHE_DIR=$D/cupy_cache
hostname; nvidia-smi --query-gpu=uuid,name,memory.total --format=csv,noheader; cat $V/FROZEN_AT; md5sum $W/code/profiles.py $W/code/kg_run.py; date
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > $W/logs/kg-step1-$J.smi & S=$!
smi() { echo "device memory so far (nvidia-smi peak): $(sort -n $W/logs/kg-step1-$J.smi | tail -1) MiB"; : > $W/logs/kg-step1-$J.smi; date; }
cd $W/code; R="$P kg_run.py $V"
$P v3_check.py $V; echo "exit $?"; date
for DD in 400 800; do timeout 20m $R 3 4 $DD $O/yc8_32_D${DD}_$J.json sz=0,1 K=0,1,2; echo "exit $?"; smi; done
for DD in 400 800; do timeout 40m $R 5 4 $DD $O/yc8_56_D${DD}_$J.json sz=0,1 K=0,1,2; echo "exit $?"; smi; done
$R 15 3 1200 $O/yc6_132_D1200_seeds_$J.json sz=1 K=0 seeds=1,2; echo "exit $?"
for ST in A B; do $R 15 3 1200 $O/yc6_132_D1200_start${ST}_$J.json sz=0,1 K=0 start=$ST; echo "exit $?"; done; smi
for X in 0.05 -0.05; do
  $R 7 3 1200 $O/yc6_60_D1200_endring${X}_$J.json sz=0,1 K=0,1 end_ring=$X; echo "exit $?"
  $R 7 3 1200 $O/yc6_60_D1200_endout${X}_$J.json sz=0,1 K=0,1 end_out=$X; echo "exit $?"
done; date
$R 7 3 1200 $O/yc6_60_D1200_rows_$J.json sz=0,1 K=0,1; echo "exit $?"
$R 7 3 2400 $O/yc6_60_D2400_rows_$J.json sz=0,1 K=0,1; echo "exit $?"; date
$R 15 3 1700 $O/yc6_132_D1700_rows_$J.json sz=0,1 K=0,1; echo "exit $?"; date
$R 11 3 2400 $O/yc6_96_D2400_rows_$J.json sz=0,1 K=0,1; echo "exit $?"; smi
kill $S
