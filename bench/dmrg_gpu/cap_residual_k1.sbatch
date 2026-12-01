#!/bin/bash
#SBATCH --job-name=dmrg-capK
#SBATCH --partition=general-gpu
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=logs/cap-%j.out
#SBATCH --error=logs/cap-%j.out
# engine side: (1) YC8, 32 spins (3 rings), v3 against the ED energies of the gap project, S_z = 0 and 1, every momentum;
# (2) residual of the solves that use all 40 Krylov vectors, YC8 56 spins and YC6 60 spins, D = 2400, both sectors (timed runs);
# (3) device memory of the triplet sector on YC8, 56 spins, D = 2400, full schedule
B=${EDC_ROOT}/dmrg_gpu; cd $B/code/bench/dmrg_gpu; R=$B/res/cap_$SLURM_JOB_ID; mkdir -p $R
export PYTHONDONTWRITEBYTECODE=1 CUPY_CACHE_DIR=${EDC_ROOT}/cupy_cache EDC_CACHE=$B/edc_cache OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; hostname; P=$B/../venv/bin/python
# an earlier run found the lowest triplet of YC8, 56 spins, at K = 1 (D = 400, 800): the solve record there, D = 2400
for K in 1 2; do $P cap_residual.py 5 4 2400 29 $K $R/YC8_L5_D2400_nup29_K$K.json 2>&1 | tail -15; done
$P cap_residual.py 5 4 2400 28 1 $R/YC8_L5_D2400_nup28_K1.json 2>&1 | tail -15
echo done
