#!/bin/bash
#SBATCH --job-name=kg-orth104
#SBATCH --partition=general-interactive
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=7
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/kg-orth104-%j.out
#SBATCH --error=logs/kg-orth104-%j.err
# Kagome gap (state identification at YC8 104 spins): further S_z = 1 states orthogonal to the saved lowest ones,
# frozen v3x (explore/second_state/more_states.py: weight 4, standard schedule, closing sweeps until no solve above
# tolerance and |dE| < 2e-7, at most 12), D = 2400.  K = 1: two states orthogonal to the start-B triplet (and to each
# other).  K = 0: two states orthogonal to the random-start triplet.
D=${EDC_ROOT}; W=$D/kagome_gap; V=$D/dmrg_gpu/v3x; P=$D/venv/bin/python; J=$SLURM_JOB_ID; ST=$W/states
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 EDC_CACHE=$D/dmrg_gpu/edc_cache CUPY_CACHE_DIR=$D/cupy_cache
hostname; nvidia-smi --query-gpu=uuid,name,memory.total --format=csv,noheader; cat $V/FROZEN_AT; date
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 1000 > $W/logs/kg-orth104-$J.smi & S=$!
M="$P $V/explore/second_state/more_states.py 9 4 2400"
$M $ST/orth104_K1_$J k1o1:11,k1o2:12 $ST/yc8_104_D2400_startB_t_4680329_Sz1_K1_seed0.npz; echo "exit $?"; date
echo "device memory so far (nvidia-smi peak): $(sort -n $W/logs/kg-orth104-$J.smi | tail -1) MiB"
$M $ST/orth104_K0_$J k0o1:11,k0o2:12 $ST/yc8_104_D2400_t_4680329_Sz1_K0_seed0.npz; echo "exit $?"; date
kill $S; echo "device memory peak (nvidia-smi): $(sort -n $W/logs/kg-orth104-$J.smi | tail -1) MiB"
