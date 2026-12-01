#!/bin/bash
#SBATCH --job-name=dmrg-v3-K
#SBATCH --partition=general-gpu
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=logs/v3K-%j.out
#SBATCH --error=logs/v3K-%j.out
# What finding the winning momentum costs our v3 on the 60-spin YC6: the frozen v3 (tag dmrg-gpu-v3), standard
# schedule from the random start, one H100, 4 cores, for the momenta other than K = 0 (K = 1, 2) in S_z = 0 and 1 at
# D = 1200 and 2400.  The K = 0 runs of the same code and schedule are in results/2026-11-23_dmrg-gpu-r3.
E=${EDC_ROOT}; B=$E/dmrg_gpu; R=$E/dmrg_levels/res_k; mkdir -p $R; cd $B/v3/bench/dmrg_gpu
export PYTHONDONTWRITEBYTECODE=1 CUPY_CACHE_DIR=$E/cupy_cache EDC_CACHE=$B/edc_cache OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; hostname; date
for D in 1200 2400; do for nup in 30 31; do for K in 1 2; do
  $E/venv/bin/python bench60.py $D gpu3 $nup $K $R/v3_D${D}_Sz$((nup-30))_K$K.json "K search" | grep -E "sweep|summary" | cut -c1-110
done; done; done; date
