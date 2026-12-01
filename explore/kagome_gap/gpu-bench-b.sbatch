#!/bin/bash
#SBATCH --job-name=kg-gpu-b
#SBATCH --partition=general-gpu
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=200G
#SBATCH --time=06:00:00
#SBATCH --output=logs/gpu-b-%j.out
#SBATCH --error=logs/gpu-b-%j.err
# Kagome DMRG project: 60-site YC6 (7 rings), every momentum, M = 0 and 1, native against mirror at D = 800, one
# seed, with the variance of the original H; then native with two more sweeps.
D=${EDC_ROOT}; W=$D/kagome_gap; P=$D/venv/bin/python; J=$SLURM_JOB_ID
export CUPY_CACHE_DIR=$D/cupy_cache EDC_CACHE=$D/edc_cache PYTHONDONTWRITEBYTECODE=1
hostname; nvidia-smi --query-gpu=index,uuid,name,memory.total --format=csv; date
G=$W/attach/kagome_dmrg_gap; cd $G
export PYTHONPATH="$W/repo:$G/dmrg_lbo:$G/dmrg_experiments:$G/dmrg_ed" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 EDC_DMRG_THREADS=1
$P dmrg_lbo/ris_pair.py --out $W/runs/$J-yc6-60-D800 --cells 3 --rings 7 --backend hybrid-cuda --order native,mirror --D-native 800 --D-mirror 800 \
   --finish-sweeps 7 --seed 0 --cache cold --variance; echo "exit $?"; date
$P dmrg_lbo/ris_pair.py --out $W/runs/$J-yc6-60-D800-native9 --cells 3 --rings 7 --backend hybrid-cuda --order native --D-native 800 \
   --finish-sweeps 9 --seed 0 --cache cold --variance; echo "exit $?"; date
