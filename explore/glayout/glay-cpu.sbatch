#!/bin/bash
#SBATCH --job-name=edc-glay-cpu
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=general-short
#SBATCH --cpus-per-task=64
#SBATCH --mem=240G
#SBATCH --time=00:30:00
#SBATCH --output=logs/glay-cpu-%j.out
#SBATCH --error=logs/glay-cpu-%j.err
# Layout engine on one 64-core node, sectors of the earlier same-node XDiag runs (2026-11-22).
D=${EDC_ROOT}
cd $D/code_sub
export PYTHONDONTWRITEBYTECODE=1 EDC_CACHE=$D/edc_cache OMP_NUM_THREADS=64 OMP_PROC_BIND=spread
hostname; lscpu | grep 'Model name'; date
P=$D/venv/bin/python
$P explore/glayout/bench_cpu.py triangular 6,0,0,6 1 sub; echo "exit $?"; date
$P explore/glayout/bench_cpu.py kagome 2,2,-2,4 1 sub; echo "exit $?"; date
