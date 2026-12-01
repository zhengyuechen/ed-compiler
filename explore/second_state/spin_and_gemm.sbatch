#!/bin/bash
#SBATCH --job-name=dmrg-s2jk
#SBATCH --partition=general-gpu
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/s2jk-%j.out
#SBATCH --error=logs/s2jk-%j.out
# (1) <S^2> of saved states: the YC8 56-spin candidates of the gap project and the YC6 96-spin states of the two-state study
# (2) (j, k) SU(2) GPU version 1, 60-spin YC6, 600 multiplets: moves with numpy einsum against chained BLAS products
B=${EDC_ROOT}/dmrg_gpu; cd $B/code; R=$B/res/s2jk_$SLURM_JOB_ID; mkdir -p $R
export PYTHONDONTWRITEBYTECODE=1 CUPY_CACHE_DIR=${EDC_ROOT}/cupy_cache EDC_CACHE=$B/edc_cache OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; hostname; P=$B/../venv/bin/python
echo "== (1) total spin of saved states"
(cd $R && $P $B/code/explore/second_state/spin_of_saved.py $B/code/explore/outside-reply-dmrg-reuse/package gpu ${EDC_ROOT}/kagome_gap/states/yc8_56_*.npz $B/res/2st_4680396/yc6_96/*.npz)
echo "== (2) (j, k) GPU version 1: moves"
for from in 0 3 1; do $P explore/dmrg/su2_gemm_gpu_test.py 7 3 600 0 0 $from $R/jk_M600_gemm_from$from.json; done
echo done
