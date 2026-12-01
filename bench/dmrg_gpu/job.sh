#!/bin/bash
# One benchmark run on the GPU of this job, with the peak device memory sampled by nvidia-smi twice a second.
#   job.sh <name> <command ...>     output: out/<name>.log, out/<name>.mem (MiB, peak in the last line)
B=${EDC_ROOT}/dmrg_gpu; n=$1; shift
( while true; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; sleep 0.5; done > $B/out/$n.mem ) & s=$!
t0=$(date +%s); "$@"; rc=$?; kill $s
echo "peak device memory (nvidia-smi) $(sort -n $B/out/$n.mem | tail -1) MiB | exit $rc | wall $(($(date +%s)-t0)) s"
