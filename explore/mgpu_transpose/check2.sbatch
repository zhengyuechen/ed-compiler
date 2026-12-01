#!/bin/bash
#SBATCH --job-name=mgpu-check2
#SBATCH --partition=general-gpu
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:h100:2
#SBATCH --mem=200G
#SBATCH --time=01:00:00
#SBATCH --output=logs/mgpu-check2-%j.out
#SBATCH --error=logs/mgpu-check2-%j.err
# Multi-GPU product with two bulk transposes per product (branch mgpu-transpose): checks and timings on 2 H100s.
D=${EDC_ROOT}
cd $D/code_mgpu_transpose/explore/mgpu_transpose
export PYTHONDONTWRITEBYTECODE=1 CUPY_CACHE_DIR=$D/cupy_cache OMP_NUM_THREADS=16 TMPDIR=$D/cache
export LD_LIBRARY_PATH=$D/nccl/site/nvidia/nccl/lib:$LD_LIBRARY_PATH NCCL_DEBUG=WARN
P=$D/venv/bin/python
hostname; nvidia-smi -L; date; cat ../../COMMIT
$P run.py topo
$P run.py small 0,1; echo "exit $?"
$P run.py big 0,1 12; echo "exit $?"
for d in 0 0,1; do $P run.py time kagome36d 12 fp64 $d; echo "exit $?"; done
for d in 0 0,1; do $P run.py time kagome36d 14 fp64 $d; echo "exit $?"; done
for d in 0 0,1; do $P run.py time kagome36d 18 fp32 $d; echo "exit $?"; done
$P run.py time kagome36d 18 fp32 0,1 exchange=nccl; echo "exit $?"
$P run.py time kagome36d 14 fp64 0,1 exchange=nccl; echo "exit $?"
for d in 0 0,1; do $P run.py time square6x6 18 fp32 $d; echo "exit $?"; done
$P run.py stream3g 12 fp64; echo "exit $?"
$P run.py stream3g 14 fp64; echo "exit $?"
$P run.py stream3g 18 fp32; echo "exit $?"
$P run.py lanczos kagome36d 18 fp32 0,1; echo "exit $?"
date
