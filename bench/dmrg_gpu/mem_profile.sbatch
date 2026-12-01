#!/bin/bash
#SBATCH --job-name=dmrg-mem
#SBATCH --partition=general-gpu
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=64G
#SBATCH --time=00:40:00
#SBATCH --output=logs/mem-%j.out
#SBATCH --error=logs/mem-%j.out
# device memory of v3 (fixed rule) on short YC6 cylinders: length at fixed D, D at fixed length, both sectors once
B=${EDC_ROOT}/dmrg_gpu; cd $B/code/bench/dmrg_gpu; R=$B/res/mem_$SLURM_JOB_ID; mkdir -p $R
export PYTHONDONTWRITEBYTECODE=1 CUPY_CACHE_DIR=${EDC_ROOT}/cupy_cache EDC_CACHE=$B/edc_cache OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; hostname; P=$B/../venv/bin/python
for L in 3 5 7 9; do $P mem_profile.py $L 3 600 "" 3 $R/L${L}_D600.json 2>&1 | tail -7; done
for L in 3 5 7 9; do $P mem_profile.py $L 3 1200 "" 3 $R/L${L}_D1200.json 2>&1 | tail -7; done
$P mem_profile.py 7 3 2400 30 3 $R/L7_D2400.json 2>&1 | tail -7
$P mem_profile.py 7 3 2400 31 3 $R/L7_D2400_Sz1.json 2>&1 | tail -7
echo done
