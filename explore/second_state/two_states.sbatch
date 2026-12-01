#!/bin/bash
#SBATCH --job-name=dmrg-2st
#SBATCH --partition=general-gpu
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=96G
#SBATCH --time=03:30:00
#SBATCH --output=logs/2st-%j.out
#SBATCH --error=logs/2st-%j.out
# on the card, then (1) several states of one sector against ED, 18 and 24 spins (the 24-spin sector has its
# two lowest levels 0.00067 apart); (2) YC6, 96 spins, S_z = 1, K = 0: candidates of three seeds, their overlaps, the lowest
# orthogonal states, D = 1200 and once more at 2400
B=${EDC_ROOT}/dmrg_gpu; cd $B/code; R=$B/res/2st_$SLURM_JOB_ID; mkdir -p $R
export PYTHONDONTWRITEBYTECODE=1 CUPY_CACHE_DIR=${EDC_ROOT}/cupy_cache EDC_CACHE=$B/edc_cache OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; hostname; P=$B/../venv/bin/python
echo "== (1) against ED on the card"
$P bench/dmrg_gpu/check_excited.py 2 3 1 9 0 512 4 4 gpu3r $R/ed18_Sz0_K0_D512.json
$P bench/dmrg_gpu/check_excited.py 3 3 0 13 1 1000 3 4 gpu3r $R/ed24_Sz1_K1_D1000.json
$P bench/dmrg_gpu/check_excited.py 3 3 0 13 1 200 3 4 gpu3r $R/ed24_Sz1_K1_D200.json
echo "== (2) YC6, 96 spins, S_z = 1, K = 0"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
$P explore/second_state/two_states.py 11 3 49 0 1200 $R/yc6_96 4 2400
echo done
