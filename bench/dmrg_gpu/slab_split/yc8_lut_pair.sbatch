#!/bin/bash
#SBATCH --job-name=yc8-lutpair
#SBATCH --partition=general-gpu
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=96G
#SBATCH --time=00:45:00
# Pre-registered: exact reference trajectory/residual/products; reconciliation
# for ALL runs; slab drops in all three measured pairs, median drop > 1%.
# A=1slabsplit B=1slablutsplit, same-card order AB, BA, AB. Each a new process.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"; src=$PWD; edc=${EDC_ROOT}; baseline=$edc/gpu3e_accept
ref=$baseline/res/4716533/run_warm_s_s0_n28.json; test -r "$ref"
dest=$src/runs/${SLURM_JOB_ID:?}; mkdir -p "$dest"; tree=$dest/clean
cp -R "$baseline/clean" "$tree"
(cd "$tree" && sha256sum -c "$src/engine.sha256")
install -m 644 "$src/../../../edc_dmrg_gpu3g1slab_lut.py" "$tree/"
install -m 644 "$src/edc_dmrg_gpu3g1slab_split.py" "$src/edc_dmrg_gpu3g1slab_lut_split.py" "$tree/"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=1 EDC_DMRG_THREADS=4
unset EDC_FACTOR_THREADS HEAVY MEMHOOK
export EDC_TREE="$tree" CUPY_CACHE_DIR="$dest/cache/cupy" EDC_CACHE="$dest/cache/edc"
mkdir -p "$CUPY_CACHE_DIR" "$EDC_CACHE"
py=$edc/venv/bin/python
nvidia-smi -L; nvidia-smi --query-gpu=uuid --format=csv,noheader; hostname
sha256sum "$src/accept_run.py" "$src/../../../edc_dmrg_gpu3g1slab_lut.py" \
  "$src/edc_dmrg_gpu3g1slab_split.py" "$src/edc_dmrg_gpu3g1slab_lut_split.py" \
  "$src/lut_pair_assess.py" "$src/engine.sha256" "$ref" > "$dest/inputs.sha256"
one() {
  /usr/bin/time -p "$py" "$src/accept_run.py" 5 4 2400 28 0 "$1" 0 "$dest/$2.json" > "$dest/$2.log" 2>&1
  echo "$(date +%T) $2 $(grep '^real' "$dest/$2.log")"
}
one 1slabsplit warmup_1slabsplit
one 1slablutsplit warmup_1slablutsplit
for p in 1 2 3; do
  if [ "$p" -eq 2 ]; then first=1slablutsplit; second=1slabsplit; else first=1slabsplit; second=1slablutsplit; fi
  echo "[\"$first\", \"$second\"]" > "$dest/pair$p.order"
  one "$first" "pair${p}_$first"
  one "$second" "pair${p}_$second"
done
"$py" "$src/lut_pair_assess.py" "$ref" "$dest" > "$dest/lut_pair_assessment.json"
head -c 2500 "$dest/lut_pair_assessment.json"
