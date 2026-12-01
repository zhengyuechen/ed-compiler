#!/bin/bash
# Common setup of the mgpu-dmrg jobs: copy of the code tree per job (COMMIT recorded), thread settings of the
# production sbatch files (bench/dmrg_gpu/slab_split), result folder.  Source it from an sbatch file.
set -euo pipefail
edc=${EDC_ROOT}; code=$edc/code_mgpu_dmrg
run=$edc/mgpu_dmrg_runs/${SLURM_JOB_ID:?}; mkdir -p "$run"; cp -R "$code" "$run/tree"; tree=$run/tree
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=1 EDC_DMRG_THREADS=4
export EDC_TREE="$tree" CUPY_CACHE_DIR=$edc/cupy_cache EDC_CACHE=$edc/mgpu_dmrg_runs/cache_edc
export LD_LIBRARY_PATH="$edc/nccl/site/nvidia/nccl/lib:${LD_LIBRARY_PATH:-}" NCCL_DEBUG=WARN
mkdir -p "$EDC_CACHE"; py=$edc/venv/bin/python; drv=$tree/bench/dmrg_gpu/mgpu/rsp_run.py
echo "job $SLURM_JOB_ID on $(hostname), commit $(cat $tree/COMMIT)"; nvidia-smi -L
# ranks N cmd...: N processes of one parallel run, started from the batch step (it sees every card of the job; srun
# steps on this cluster were given one card, a test run).  Each gets SLURM_PROCID = SLURM_LOCALID = its rank.
ranks() {
  local n=$1; shift; local pids=() k st=0
  for ((k=0; k<n; k++)); do SLURM_PROCID=$k SLURM_LOCALID=$k SLURM_NTASKS=$n "$@" & pids+=($!); done
  for k in "${pids[@]}"; do wait $k || st=1; done
  return $st
}
echo "batch step sees CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
