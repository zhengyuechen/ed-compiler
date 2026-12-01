#!/bin/bash
#SBATCH --job-name=dmrg-cap
#SBATCH --partition=general-gpu
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=logs/cap-%j.out
#SBATCH --error=logs/cap-%j.out
# engine side: (1) YC8, 32 spins (3 rings), v3 against the ED energies of the gap project, S_z = 0 and 1, every momentum;
# (2) residual of the solves that use all 40 Krylov vectors, YC8 56 spins and YC6 60 spins, D = 2400, both sectors (timed runs);
# (3) device memory of the triplet sector on YC8, 56 spins, D = 2400, full schedule
B=${EDC_ROOT}/dmrg_gpu; cd $B/code/bench/dmrg_gpu; R=$B/res/cap_$SLURM_JOB_ID; mkdir -p $R
export PYTHONDONTWRITEBYTECODE=1 CUPY_CACHE_DIR=${EDC_ROOT}/cupy_cache EDC_CACHE=$B/edc_cache OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; hostname; P=$B/../venv/bin/python
echo "== YC8, 32 spins against ED (gap project: E0 = -14.3968464, E1 = -14.2397261)"
for D in 1200 2400; do for K in 0 1 2; do for nup in 16 17; do $P cap_residual.py 3 4 $D $nup $K $R/YC8_L3_D${D}_nup${nup}_K$K.json 2>&1 | grep -E "^kagome|last sweep|Error|Traceback"; done; done; done
echo "== residual at the cap"
for nup in 28 29; do $P cap_residual.py 5 4 2400 $nup 0 $R/YC8_L5_D2400_nup$nup.json 2>&1 | tail -15; done
for nup in 30 31; do $P cap_residual.py 7 3 2400 $nup 0 $R/YC6_L7_D2400_nup$nup.json 2>&1 | tail -15; done
echo "== memory, YC8 56 spins, S_z = 1"
$P mem_profile_k.py 5 4 2400 29 9 $R/mem_YC8_L5_D2400_nup29.json 2>&1 | tail -8
echo done
