#!/bin/bash
#SBATCH --job-name=kg-adaptive3
#SBATCH --partition=general-gpu
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=7
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/adaptive3-%j.out
#SBATCH --error=logs/adaptive3-%j.out
# H100 adaptive line: the ladder twice on YC8 56, D = 2400, S_z = 0 K = 1 (random seed 0) ran out of device memory
# in a test run (20.7 GB Krylov block requested with 66 GB held by the pool).  Again with the pool's cached blocks freed
# after every sweep (free=1), and the same continuation check.
E=${EDC_ROOT}; V=$E/dmrg_gpu/v3r-state; KG=$E/kagome_gap/code; W=$E/kagome_gap/adaptive; P=$E/venv/bin/python; J=$SLURM_JOB_ID
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 EDC_CACHE=$E/dmrg_gpu/edc_cache CUPY_CACHE_DIR=$E/cupy_cache
mkdir -p $W/out $W/states/$J; hostname; nvidia-smi --query-gpu=uuid,name,memory.total --format=csv,noheader; md5sum $W/adaptive_h100.py; date
L2=1e-2,1e-2,1e-3,1e-3,1e-4,1e-5,1e-6,1e-2,1e-2,1e-3,1e-3,1e-4,1e-5,1e-6
$P $W/adaptive_h100.py $V $KG 5 4 2400 $W/out/yc8_56_D2400_twice_free_random_Sz0K1_$J.json sz=0 K=1 start=random seed=0 ladder=$L2 continue=1 free=1 save=$W/states/$J; echo "exit $?"; date
