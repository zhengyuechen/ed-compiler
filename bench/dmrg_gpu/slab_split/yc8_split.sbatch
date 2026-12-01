#!/bin/bash
#SBATCH --job-name=yc8-slabsplit
#SBATCH --partition=general-gpu
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=96G
#SBATCH --time=00:30:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
src=$PWD
edc=${EDC_ROOT}
baseline=$edc/gpu3e_accept
ref=$baseline/res/4716533/run_warm_s_s0_n28.json
test -r "$ref"
# Every job gets an isolated, writable copy. The originals serve as inputs.
dest=$src/runs/$SLURM_JOB_ID
mkdir -p "$src/runs"
mkdir "$dest"
tree=$dest/clean
cp -R "$baseline/clean" "$tree"
(cd "$tree" && sha256sum -c "$src/engine.sha256")
install -m 644 "$src/edc_dmrg_gpu3g1slab_split.py" "$tree/"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=1 EDC_DMRG_THREADS=4
unset EDC_FACTOR_THREADS HEAVY MEMHOOK
export EDC_TREE="$tree" CUPY_CACHE_DIR="$dest/cache/cupy" EDC_CACHE="$dest/cache/edc"
mkdir -p "$CUPY_CACHE_DIR" "$EDC_CACHE"
python_bin=$edc/venv/bin/python
nvidia-smi -L
hostname
sha256sum "$src/accept_run.py" "$src/edc_dmrg_gpu3g1slab_split.py" "$src/assess_split.py" "$ref" > "$dest/inputs.sha256"
for pass in cold warm; do
    /usr/bin/time -p "$python_bin" "$src/accept_run.py" 5 4 2400 28 0 1slabsplit 0 "$dest/$pass.json" > "$dest/$pass.log" 2>&1
done
"$python_bin" "$src/assess_split.py" "$ref" "$dest/warm.json" | tee "$dest/assessment.json"

