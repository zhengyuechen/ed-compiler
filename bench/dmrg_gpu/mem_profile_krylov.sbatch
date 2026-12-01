#!/bin/bash
#SBATCH --job-name=dmrg-mem
#SBATCH --partition=general-gpu
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=logs/mem-%j.out
#SBATCH --error=logs/mem-%j.out
# device memory of v3 (fixed rule) on full schedule (9 sweeps at D, closing sweeps with the tight tolerance): how many of the 40 reserved Krylov vectors are used
B=${EDC_ROOT}/dmrg_gpu; cd $B/code/bench/dmrg_gpu; R=$B/res/mem_$SLURM_JOB_ID; mkdir -p $R
export PYTHONDONTWRITEBYTECODE=1 CUPY_CACHE_DIR=${EDC_ROOT}/cupy_cache EDC_CACHE=$B/edc_cache OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; hostname; P=$B/../venv/bin/python
for nup in 30 31; do $P mem_profile_k.py 7 3 2400 $nup 9 $R/YC6_L7_D2400_nup${nup}_full.json 2>&1 | tail -8; done
for D in 1200 2400; do $P mem_profile_k.py 5 4 $D "" 9 $R/YC8_L5_D${D}_full.json 2>&1 | tail -8; done
echo done
