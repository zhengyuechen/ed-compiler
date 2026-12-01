#!/bin/bash
#SBATCH --job-name=dmrg-gemm-g
#SBATCH --partition=general-gpu
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH --output=logs/gemm-%j.out
#SBATCH --error=logs/gemm-%j.out
# v3 with grouped cuBLAS calls for the matrix products of one product (edc_dmrg_gpu3g.py), free exploration of the
# benchmark study after its assigned work (2026-11-24).  1. 18 spins against ED (check_small.py gpu3g).  2. The product
# of every layer on the saved states of the three-level comparison, v3 against grouped, same engine state.  3. Whole runs,
# standard schedule, seed 0, S_z = 0 and 1, D = 1200 and 2400: v3 and v3g alternately on this card.
E=${EDC_ROOT}; B=$E/dmrg_levels; S=$B/states; R=$B/res_g; mkdir -p $R; C=$B/code
export PYTHONDONTWRITEBYTECODE=1 CUPY_CACHE_DIR=$E/cupy_cache EDC_CACHE=$B/edc_cache_g OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=1 EDC_DMRG_THREADS=4; P=$E/venv/bin/python
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; hostname; date
cd $C/bench/dmrg_gpu; echo "== 18 spins against ED"; $P check_small.py $R/check_small_gpu3g.json gpu3g 2>&1 | tail -n 14 | cut -c1-180 || exit 1; date
cd $C/bench/dmrg_levels; for c in D1200_Sz0 D2400_Sz0 D1200_Sz1 D2400_Sz1; do echo "== products, $c"; $P gemm_check.py $S/$c.state.npz $S/$c.pass.npz $R/products_$c.json | cut -c1-220; done; date
cd $C/bench/dmrg_gpu; for D in 1200 2400; do for nup in 30 31; do for w in gpu3 gpu3g; do
  $P bench60.py $D $w $nup 0 $R/run_${w}_D${D}_Sz$((nup-30)).json "grouped GEMM test" | grep -E "summary" | cut -c1-330; done; done; done; date
