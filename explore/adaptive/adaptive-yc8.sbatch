#!/bin/bash
#SBATCH --job-name=kg-adaptive
#SBATCH --partition=general-gpu
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=7
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/adaptive-%j.out
#SBATCH --error=logs/adaptive-%j.out
# H100 adaptive line: YC8, 5 rings (56 spins), D = 2400, the gap pair S_z = 0 K = 0 and S_z = 1 K = 1, frozen
# v3r-state, settings of a test run (7 cores, OpenBLAS 1 thread).  Per task one process: main run, re-expansion check,
# continuation with the full standard ladder.  Ladders: standard (baseline, same node), 1e-3,1e-4 (the outside package's),
# 1e-2,1e-3,1e-4.  Starts: random seed 0 and pattern B.  First a 20-spin smoke test.
E=${EDC_ROOT}; V=$E/dmrg_gpu/v3r-state; KG=$E/kagome_gap/code; W=$E/kagome_gap/adaptive; P=$E/venv/bin/python; J=$SLURM_JOB_ID
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 EDC_CACHE=$E/dmrg_gpu/edc_cache CUPY_CACHE_DIR=$E/cupy_cache
mkdir -p $W/out $W/states/$J; hostname; nvidia-smi --query-gpu=uuid,name,memory.total --format=csv,noheader; cat $V/FROZEN_AT; md5sum $KG/profiles.py $W/adaptive_h100.py; date
R="$P $W/adaptive_h100.py $V $KG"
$R 2 4 256 $W/out/smoke_$J.json sz=1 K=1 ladder=1e-3,1e-4 challenge=1 continue=1 save=$W/states/$J || exit 1
for L in 1e-3,1e-4 standard 1e-2,1e-3,1e-4; do for S in random B; do for T in "0 0" "1 1"; do set -- $T
  $R 5 4 2400 $W/out/yc8_56_D2400_${L//,/_}_${S}_Sz$1K$2_$J.json sz=$1 K=$2 start=$S seed=0 ladder=$L challenge=1 continue=1 save=$W/states/$J; echo "exit $?"; date
done; done; done
du -sh $W/states/$J
