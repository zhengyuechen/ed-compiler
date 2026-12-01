#!/bin/bash
#SBATCH --job-name=kg-kdiag
#SBATCH --partition=general-gpu
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=7
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=logs/kdiag-%j.out
#SBATCH --error=logs/kdiag-%j.out
# H100 adaptive line, free exploration: why S_z = 0 K = 1 and S_z = 1 K = 2 of YC8 56 spins do not converge at
# D = 2400.  From the saved end states of the "ladder twice" runs: 2 closing sweeps as before (40-vector cap), then 4 with
# up to 3 restarts of a capped solve from its Ritz vector; per solve the local Ritz spacing.  Contrast: the converged gap
# pair (S_z = 0 K = 0, S_z = 1 K = 1, random start).
E=${EDC_ROOT}; V=$E/dmrg_gpu/v3r-state; KG=$E/kagome_gap/code; W=$E/kagome_gap/adaptive; P=$E/venv/bin/python; J=$SLURM_JOB_ID
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 EDC_CACHE=$E/dmrg_gpu/edc_cache CUPY_CACHE_DIR=$E/cupy_cache
hostname; nvidia-smi --query-gpu=uuid,name,memory.total --format=csv,noheader; md5sum $W/krylov_diag.py; date
for F in 4681106/yc8_56_D2400_twice_free_random_Sz0K1_4681106 4681007/yc8_56_D2400_twice_random_Sz1K2_4681007 \
         4681007/yc8_56_D2400_twice_random_Sz1K1_4681007 4681007/yc8_56_D2400_twice_random_Sz0K0_4681007; do
  $P $W/krylov_diag.py $V $KG $W/states/${F}_main.npz 5 4 2400 $W/out/kdiag_$(basename $F)_$J.json plain=2 restart=4 R=3; echo "exit $?"; date
done
