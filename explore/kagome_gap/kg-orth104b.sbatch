#!/bin/bash
#SBATCH --job-name=kg-orth104b
#SBATCH --partition=general-interactive
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=7
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/kg-orth104b-%j.out
#SBATCH --error=logs/kg-orth104b-%j.err
# Kagome gap (state identification at YC8 104 spins), second attempt with the memory options of the frozen v3x2
# (excited(..., maxit=24, host_stored=True)); driver kg_more.py = more_states.py of v3x2 with those two options; D = 2400,
# weight 4.  (1) K = 0: two S_z = 1 states orthogonal to the random-start K = 0 triplet (and to each other).
# (2) K = 1: one state orthogonal to the start-B and start-A triplets (is there a level between A and k1o1?), then one more
# orthogonal to those and to it.
D=${EDC_ROOT}; W=$D/kagome_gap; V=$D/dmrg_gpu/v3x2; P=$D/venv/bin/python; J=$SLURM_JOB_ID; ST=$W/states
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 EDC_CACHE=$D/dmrg_gpu/edc_cache CUPY_CACHE_DIR=$D/cupy_cache
export EDC_ENGINE=$V EDC_MAXIT=24 EDC_HOST_STORED=1
hostname; nvidia-smi --query-gpu=uuid,name,memory.total --format=csv,noheader; cat $V/FROZEN_AT; md5sum $W/code/kg_more.py; date
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 1000 > $W/logs/kg-orth104b-$J.smi & S=$!
M="$P $W/code/kg_more.py 9 4 2400"
$M $ST/orth104_K0_$J k0o1:11,k0o2:12 $ST/yc8_104_D2400_t_4680329_Sz1_K0_seed0.npz; echo "exit $?"; date
echo "device memory so far (nvidia-smi peak): $(sort -n $W/logs/kg-orth104b-$J.smi | tail -1) MiB"
$M $ST/orth104_K1p_$J k1p1:21,k1p2:22 $ST/yc8_104_D2400_startB_t_4680329_Sz1_K1_seed0.npz $ST/yc8_104_D2400_startA_t_4680329_Sz1_K1_seed0.npz; echo "exit $?"; date
kill $S; echo "device memory peak (nvidia-smi): $(sort -n $W/logs/kg-orth104b-$J.smi | tail -1) MiB"
