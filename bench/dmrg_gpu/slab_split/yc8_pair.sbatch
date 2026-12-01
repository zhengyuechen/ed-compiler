#!/bin/bash
#SBATCH --job-name=yc8-slabpair
#SBATCH --partition=general-gpu
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=96G
#SBATCH --time=00:45:00
# Same-card paired timing, YC8 56 spins nup=28 K=0 D=2400 seed=0 (acceptance input of 4716533/4716547): warm-up runs of
# both versions, then three pairs 1slab / 1slabsplit with the order A B, B A, A B.  Every run is its own process.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?}"; src=$PWD; edc=${EDC_ROOT}; baseline=$edc/gpu3e_accept
ref=$baseline/res/4716533/run_warm_s_s0_n28.json; test -r "$ref" || exit 1
dest=$src/runs/$SLURM_JOB_ID; mkdir -p "$dest"; tree=$dest/clean; cp -R "$baseline/clean" "$tree"
(cd "$tree" && sha256sum -c "$src/engine.sha256") || exit 1
install -m 644 "$src/edc_dmrg_gpu3g1slab_split.py" "$tree/"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=1 EDC_DMRG_THREADS=4
unset EDC_FACTOR_THREADS HEAVY MEMHOOK
export EDC_TREE="$tree" CUPY_CACHE_DIR="$dest/cache/cupy" EDC_CACHE="$dest/cache/edc"; mkdir -p "$CUPY_CACHE_DIR" "$EDC_CACHE"
py=$edc/venv/bin/python; nvidia-smi -L; nvidia-smi --query-gpu=uuid --format=csv,noheader; hostname
sha256sum "$src/accept_run.py" "$src/edc_dmrg_gpu3g1slab_split.py" "$src/pair_assess.py" "$src/assess_split.py" "$ref" > "$dest/inputs.sha256"
one() { /usr/bin/time -p "$py" "$src/accept_run.py" 5 4 2400 28 0 "$1" 0 "$dest/$2.json" > "$dest/$2.log" 2>&1; echo "$(date +%T) $2 rc=$? $(grep '^real' $dest/$2.log)"; }
one 1slab warmup_1slab; one 1slabsplit warmup_1slabsplit
for p in 1 2 3; do
  if [ $p -eq 2 ]; then first=1slabsplit; second=1slab; else first=1slab; second=1slabsplit; fi
  echo "[\"$first\", \"$second\"]" > "$dest/pair$p.order"; one $first pair${p}_$first; one $second pair${p}_$second
done
"$py" "$src/pair_assess.py" "$ref" "$dest" > "$dest/pair_assessment.json"; echo "assess rc=$?"; head -c 1500 "$dest/pair_assessment.json"
