#!/bin/bash
#SBATCH --job-name=yc8-lutprobe
#SBATCH --partition=general-gpu
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=96G
#SBATCH --time=00:30:00
# One observer run; identity and reuse are assessed without changing the engine.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"; src=$PWD; edc=${EDC_ROOT}; baseline=$edc/gpu3e_accept
ref=$baseline/res/4716533/run_warm_s_s0_n28.json; test -r "$ref"
dest=$src/runs/${SLURM_JOB_ID:?}; mkdir -p "$dest"; tree=$dest/clean
cp -R "$baseline/clean" "$tree"
(cd "$tree" && sha256sum -c "$src/engine.sha256")
install -m 644 "$src/../../../edc_dmrg_gpu3g1slab_lut.py" "$src/edc_dmrg_gpu3g1slab_lut_probe.py" "$tree/"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=1 EDC_DMRG_THREADS=4
unset EDC_FACTOR_THREADS HEAVY MEMHOOK
export EDC_TREE="$tree" CUPY_CACHE_DIR="$dest/cache/cupy" EDC_CACHE="$dest/cache/edc"
mkdir -p "$CUPY_CACHE_DIR" "$EDC_CACHE"
py=$edc/venv/bin/python
nvidia-smi -L; nvidia-smi --query-gpu=uuid --format=csv,noheader; hostname
sha256sum "$src/accept_run.py" "$src/../../../edc_dmrg_gpu3g1slab_lut.py" \
  "$src/edc_dmrg_gpu3g1slab_lut_probe.py" "$src/lut_repeat_assess.py" \
  "$src/yc8_lut_probe.sbatch" "$src/engine.sha256" "$ref" > "$dest/inputs.sha256"
/usr/bin/time -p "$py" "$src/accept_run.py" 5 4 2400 28 0 1slablutprobe 0 "$dest/probe.json" > "$dest/probe.log" 2>&1
"$py" "$src/lut_repeat_assess.py" "$dest/probe.json" "$ref" > "$dest/lut_repeat_assessment.log"
