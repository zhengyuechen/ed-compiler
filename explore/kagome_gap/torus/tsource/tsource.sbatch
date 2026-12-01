#!/bin/bash
#SBATCH --job-name=tsource
#SBATCH --partition=general-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=2:00:00
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=tsource-%j.out
#SBATCH --error=tsource-%j.err
set -euo pipefail
if [[ -z ${SLURM_JOB_ID:-} ]]; then
    exec sbatch --export=ALL --time="${TIME_LIMIT:-2:00:00}" "$0" "$@"
fi
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8
export CUPY_CACHE_DIR=${EDC_ROOT}/cupy_cache
PY=${EDC_ROOT}/venv/bin/python
if [[ -z ${TREE:-} ]]; then
    TREE=${SLURM_SUBMIT_DIR:?}
    while [[ ! -f "$TREE/edc_triplet_source.py" ]]; do
        if [[ "$TREE" == / ]]; then
            echo 'Cannot find edc_triplet_source.py; export TREE' >&2
            exit 2
        fi
        TREE=$(dirname "$TREE")
    done
fi
TREE=$(cd "$TREE" && pwd)
export TREE
hostname
date --iso-8601=seconds
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cat "$TREE/COMMIT" 2>/dev/null || git -C "$TREE" rev-parse HEAD || true
memory_csv="${SLURM_SUBMIT_DIR}/tsource-${SLURM_JOB_ID}-gpu-memory.csv"
printf 'timestamp,memory_used_MiB\n' > "$memory_csv"
(
    while true; do
        stamp=$(date --iso-8601=seconds)
        nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | while read -r used; do
            printf '%s,%s\n' "$stamp" "$used"
        done
        sleep 5
    done
) >> "$memory_csv" &
sampler=$!
cleanup() {
    status=$?
    trap - EXIT
    kill "$sampler" 2>/dev/null || true
    wait "$sampler" 2>/dev/null || true
    awk -F, 'NR>1 {if ($2>peak) peak=$2} END {print "nvidia-smi peak memory.used MiB:", peak+0}' "$memory_csv"
    date --iso-8601=seconds
    exit "$status"
}
trap cleanup EXIT
read -r -a command_args <<< "${CMD:-check_small}"
entry=${command_args[0]}
args=("${command_args[@]:1}")
cd "${SLURM_SUBMIT_DIR}"   # relative out=/rules= paths belong to the run directory (job 4718378 wrote into the tree)
base="$TREE/explore/kagome_gap/torus/tsource"
case "$entry" in
    check_small) "$PY" "$base/check_small.py" "${args[@]}" ;;
    recover|recover_probe) "$PY" "$base/recover_probe.py" "${args[@]}" ;;
    measure) "$PY" "$TREE/edc_triplet_source.py" "${args[@]}" ;;
    compare) "$PY" "$base/compare.py" "${args[@]}" ;;
    *) echo "Unknown CMD: $entry" >&2; exit 2 ;;
esac
