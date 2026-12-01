#!/bin/bash
#SBATCH --job-name=kg-gpu-a
#SBATCH --partition=general-gpu
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=160G
#SBATCH --time=03:00:00
#SBATCH --output=logs/gpu-a-%j.out
#SBATCH --error=logs/gpu-a-%j.err
# Kagome DMRG project, step 1: the two outside packages as shipped, on one H100, on the small cylinders with
# exact answers.  Mirror parity: 24-site YC6 (and native with one more sweep).  Residual correction: its own check,
# then its 32-site YC8 pilot (exact reference inside).
D=${EDC_ROOT}; W=$D/kagome_gap; P=$D/venv/bin/python; J=$SLURM_JOB_ID
export CUPY_CACHE_DIR=$D/cupy_cache EDC_CACHE=$D/edc_cache PYTHONDONTWRITEBYTECODE=1
hostname; nvidia-smi --query-gpu=index,uuid,name,memory.total,driver_version --format=csv; date
$P -c 'import cupy as cp, numpy, scipy; print(cp.__version__, numpy.__version__, scipy.__version__)'
G=$W/attach/kagome_dmrg_gap; cd $G
export PYTHONPATH="$W/repo:$G/dmrg_lbo:$G/dmrg_experiments:$G/dmrg_ed" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 EDC_DMRG_THREADS=1
$P dmrg_experiments/check_hybrid.py --pilot dmrg_lbo/pilot24.npz --device cuda; echo "exit $?"; date
$P dmrg_lbo/ris_pair.py --out $W/runs/$J-ed24 --cells 3 --rings 3 --backend hybrid-cuda --order native,mirror --D-native 112,120,128 --D-mirror 112,120,128 \
   --finish-sweeps 6 --energy-tol 1e-4 --gap-tol 1e-4 --spin-tol 1e-3 --cache cold --repeats 3 --variance; echo "exit $?"; date
$P dmrg_lbo/ris_pair.py --out $W/runs/$J-ed24-native7 --cells 3 --rings 3 --backend hybrid-cuda --order native --D-native 112,120,128 \
   --finish-sweeps 7 --energy-tol 1e-4 --gap-tol 1e-4 --spin-tol 1e-3 --cache cold --repeats 3 --variance; echo "exit $?"; date
$P dmrg_lbo/ris_pair.py --out $W/runs/$J-ed24-native8 --cells 3 --rings 3 --backend hybrid-cuda --order native --D-native 112,120,128 \
   --finish-sweeps 8 --energy-tol 1e-4 --gap-tol 1e-4 --spin-tol 1e-3 --cache cold --repeats 3 --variance; echo "exit $?"; date
R=$W/attach/kagome_dmrg_study; cd $R
export EDC_REPO=$W/repo PYTHONPATH="$W/repo" OMP_NUM_THREADS=8 EDC_DMRG_THREADS=8
$P ris/check_ring_ritz.py; echo "exit $?"; date
$P ris/pilot.py --out $W/runs/$J-yc8-24 --cells 4 --rings 2 --ends cell --D 32 48 64 96 128; echo "exit $?"; date
$P ris/pilot.py --out $W/runs/$J-yc8-32; echo "exit $?"; date
