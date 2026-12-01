#!/bin/bash
#SBATCH --job-name=check-lutdev
#SBATCH --partition=general-gpu
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=96G
#SBATCH --time=00:15:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"; src=$PWD; edc=${EDC_ROOT}; baseline=$edc/gpu3e_accept
dest=$src/runs/${SLURM_JOB_ID:?}; mkdir -p "$dest"; tree=$dest/clean
cp -R "$baseline/clean" "$tree"
(cd "$tree" && sha256sum -c "$src/engine.sha256")
install -m 644 "$src/../../../edc_dmrg_gpu3g1slab_lut.py" "$tree/"
install -m 644 "$src/edc_dmrg_gpu3g1slab_split.py" "$src/edc_dmrg_gpu3g1slab_lut_split.py" "$tree/"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=1 EDC_DMRG_THREADS=4
unset EDC_FACTOR_THREADS HEAVY MEMHOOK
export EDC_TREE="$tree" CUPY_CACHE_DIR="$dest/cache/cupy" EDC_CACHE="$dest/cache/edc"
mkdir -p "$CUPY_CACHE_DIR" "$EDC_CACHE"
sha256sum "$src/check_lut_dev.py" "$src/../../../edc_dmrg_gpu3g1slab_lut.py" \
  "$src/edc_dmrg_gpu3g1slab_split.py" "$src/edc_dmrg_gpu3g1slab_lut_split.py" \
  "$src/lut_pair_assess.py" "$src/check_lut_dev.sbatch" "$src/engine.sha256" > "$dest/inputs.sha256"
nvidia-smi -L; hostname
/usr/bin/time -p "$edc/venv/bin/python" "$src/check_lut_dev.py" > "$dest/check_lut_dev.log" 2>&1
tail -n 30 "$dest/check_lut_dev.log"
