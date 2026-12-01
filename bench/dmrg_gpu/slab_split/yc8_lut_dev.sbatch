#!/bin/bash
#SBATCH --job-name=yc8-lutdev
#SBATCH --partition=general-gpu
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=96G
#SBATCH --time=01:00:00
# Criteria are fixed in lut_dev_assess.py before execution. A=1slab,
# B=1slablut, C=1slablutdev; warm each, then ABC / CAB / BCA, new processes.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"; src=$PWD; edc=${EDC_ROOT}; baseline=$edc/gpu3e_accept
ref=$baseline/res/4716533/run_warm_s_s0_n28.json; test -r "$ref"
dest=$src/runs/${SLURM_JOB_ID:?}; mkdir -p "$dest"; tree=$dest/clean
cp -R "$baseline/clean" "$tree"
(cd "$tree" && sha256sum -c "$src/engine.sha256")
install -m 644 "$src/../../../edc_dmrg_gpu3g1slab_lut.py" "$tree/"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=1 EDC_DMRG_THREADS=4
unset EDC_FACTOR_THREADS HEAVY MEMHOOK
export EDC_TREE="$tree" CUPY_CACHE_DIR="$dest/cache/cupy" EDC_CACHE="$dest/cache/edc"
mkdir -p "$CUPY_CACHE_DIR" "$EDC_CACHE"
py=$edc/venv/bin/python
nvidia-smi -L; nvidia-smi --query-gpu=uuid --format=csv,noheader; hostname
sha256sum "$src/accept_run.py" "$src/../../../edc_dmrg_gpu3g1slab_lut.py" \
  "$src/lut_dev_assess.py" "$src/yc8_lut_dev.sbatch" "$src/engine.sha256" "$ref" > "$dest/inputs.sha256"
one() {
  /usr/bin/time -p "$py" "$src/accept_run.py" 5 4 2400 28 0 "$1" 0 "$dest/$2.json" > "$dest/$2.log" 2>&1
  echo "$(date +%T) $2 $(grep '^real' "$dest/$2.log")"
}
one 1slab warmup_1slab
one 1slablut warmup_1slablut
one 1slablutdev warmup_1slablutdev
for r in 1 2 3; do
  case "$r" in
    1) order=(1slab 1slablut 1slablutdev) ;;
    2) order=(1slablutdev 1slab 1slablut) ;;
    3) order=(1slablut 1slablutdev 1slab) ;;
  esac
  printf '["%s", "%s", "%s"]\n' "${order[@]}" > "$dest/round$r.order"
  for version in "${order[@]}"; do
    one "$version" "round${r}_$version"
  done
done
"$py" "$src/lut_dev_assess.py" "$ref" "$dest" > "$dest/lut_dev_assessment.json"
head -c 2500 "$dest/lut_dev_assessment.json"
