#!/bin/bash
#SBATCH --job-name=dmrg-cl2400
#SBATCH --partition=general-gpu
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --output=logs/cl2400-%j.out
#SBATCH --error=logs/cl2400-%j.out
# YC6, 96 spins, S_z = 1, K = 0: (1) Ritz levels and Ritz-state profiles of the nine D = 1200 states (rerun with profiles);
# (2) three further D = 2400 states orthogonal to A and B (and to each other); (3) Ritz levels and profiles of the five D = 2400 states;
# (4) <S^2> of the new states and of the YC8 56-spin D = 2400 S_z = 1 K = 2 state
B=${EDC_ROOT}/dmrg_gpu; cd $B/code; R=$B/res/cl2400_$SLURM_JOB_ID; mkdir -p $R; Y=$B/res/2st_4680396/yc6_96
export PYTHONDONTWRITEBYTECODE=1 CUPY_CACHE_DIR=${EDC_ROOT}/cupy_cache EDC_CACHE=$B/edc_cache OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; hostname; P=$B/../venv/bin/python
echo "== (1) D = 1200, nine states"
$P explore/second_state/ritz.py 11 3 $R/ritz_D1200.json gpu $Y/cand2.npz $Y/B11.npz $Y/B12.npz $Y/B13.npz $Y/C31.npz $Y/cand1.npz $Y/notB21.npz $Y/notB22.npz $Y/cand0.npz
echo "== (2) D = 2400, three more states"
$P explore/second_state/more_states.py 11 3 2400 $R c1:31,c2:32,c3:33 $Y/A_D2400.npz $Y/B_D2400.npz
echo "== (3) D = 2400, Ritz"
$P explore/second_state/ritz.py 11 3 $R/ritz_D2400.json gpu $Y/A_D2400.npz $Y/B_D2400.npz $R/c1.npz $R/c2.npz $R/c3.npz
echo "== (4) total spin"
(cd $R && $P $B/code/explore/second_state/spin_of_saved.py $B/code/explore/outside-reply-dmrg-reuse/package gpu $R/c1.npz $R/c2.npz $R/c3.npz ${EDC_ROOT}/kagome_gap/states/yc8_56_D2400_4680329_Sz1_K2_seed0.npz)
echo done
