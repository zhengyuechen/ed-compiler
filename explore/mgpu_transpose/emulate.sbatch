#!/bin/bash
#SBATCH --job-name=mgpu-emul
#SBATCH --partition=general-cpu
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/mgpu-emul-%j.out
#SBATCH --error=logs/mgpu-emul-%j.err
# Host check of the multi-GPU transpose product (generated kernels compiled as C++), branch mgpu-transpose.
D=${EDC_ROOT}
cd $D/code_mgpu_transpose
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 TMPDIR=$D/cache
hostname; date; cat COMMIT
$D/venv/bin/python explore/mgpu_transpose/emulate.py; echo "exit $?"
date
