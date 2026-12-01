#!/bin/bash
#SBATCH --job-name=su2sym
#SBATCH --partition=general-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=2:00:00
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=su2sym-%j.out
#SBATCH --error=su2sym-%j.err

# Use `bash path/to/su2sym.sbatch` to apply TIME_LIMIT at submission.
# Slurm does not expand environment variables inside #SBATCH directives.
set -euo pipefail
if [[ -z ${SLURM_JOB_ID:-} ]]; then
    exec sbatch --time="${TIME_LIMIT:-2:00:00}" "$0" "$@"
fi

export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8
export CUPY_CACHE_DIR=${EDC_ROOT}/cupy_cache
PY=${EDC_ROOT}/venv/bin/python
SUBMIT=${SLURM_SUBMIT_DIR:?SLURM_SUBMIT_DIR is required}
if [[ -z ${TREE:-} ]]; then
    # Start at the requested two levels up. In this repository su2sym is
    # actually four levels below root, so check ancestors rather than guess.
    candidate=$(cd "$SUBMIT/../.." && pwd -P)
    if [[ -f $SUBMIT/edc_su2_sym.py ]]; then
        candidate=$SUBMIT
    fi
    while [[ ! -f $candidate/edc_su2_sym.py && $candidate != / ]]; do
        candidate=$(dirname "$candidate")
    done
    TREE=$candidate
fi
TREE=$(cd "$TREE" && pwd -P)
[[ -f $TREE/edc_su2_sym.py ]] || { echo 'Cannot locate tree; export TREE=/absolute/repository/root' >&2; exit 2; }
export TREE
CHECKS=$TREE/explore/kagome_gap/torus/su2sym
cd "$SUBMIT"
hostname
date --iso-8601=seconds
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
git -C "$TREE" rev-parse HEAD || true

MEMFILE=${MEMFILE:-$SUBMIT/su2sym-${SLURM_JOB_ID}-gpu-memory.csv}
echo "GPU memory samples (MiB): $MEMFILE"
monitor() {
    while true; do
        nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits >> "$MEMFILE" || true
        sleep 5
    done
}
: > "$MEMFILE"
monitor &
MONITOR_PID=$!
finish() {
    status=$?
    trap - EXIT INT TERM
    kill "$MONITOR_PID" 2>/dev/null || true
    wait "$MONITOR_PID" 2>/dev/null || true
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits >> "$MEMFILE" || true
    awk 'BEGIN {m=0} /^[0-9]+$/ {if ($1>m) m=$1} END {printf "peak sampled nvidia-smi memory.used: %g MiB\n",m}' "$MEMFILE"
    date --iso-8601=seconds
    exit "$status"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# CMD is shell-like whitespace-separated arguments, not executable shell code.
# Quote-free paths are expected; symlink paths containing spaces before use.
read -r -a command_args <<< "${CMD:-check24}"
case ${command_args[0]} in
    check24) "$PY" "$CHECKS/check24.py" "${command_args[@]:1}" ;;
    check48) "$PY" "$CHECKS/check48.py" "${command_args[@]:1}" ;;
    measure) "$PY" "$TREE/edc_su2_sym.py" "${command_args[@]:1}" ;;
    *) echo 'CMD must start with check24, check48, or measure' >&2; exit 2 ;;
esac
