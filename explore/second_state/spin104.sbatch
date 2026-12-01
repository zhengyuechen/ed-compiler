#!/bin/bash
#SBATCH --job-name=dmrg-s2-104
#SBATCH --partition=general-cpu
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/s2-104-%j.out
#SBATCH --error=logs/s2-104-%j.out
# <S^2> of the saved YC8 104-spin states of a test run (host engine, tensors only)
cd ${EDC_ROOT}/dmrg_gpu/code; R=${EDC_ROOT}/dmrg_gpu/res/s2_104_$SLURM_JOB_ID; mkdir -p $R; cd $R
export PYTHONDONTWRITEBYTECODE=1 EDC_CACHE=${EDC_ROOT}/dmrg_gpu/edc_cache_cpu OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8
${EDC_ROOT}/dmrg_gpu/../venv/bin/python ${EDC_ROOT}/dmrg_gpu/code/explore/second_state/spin_of_saved.py ${EDC_ROOT}/dmrg_gpu/code/explore/outside-reply-dmrg-reuse/package ${EDC_ROOT}/kagome_gap/states/yc8_104_*.npz
echo done
