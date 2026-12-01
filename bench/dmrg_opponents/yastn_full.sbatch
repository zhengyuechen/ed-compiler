#!/bin/bash
#SBATCH --job-name=dmrg-yastn-full
#SBATCH --partition=general-gpu
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --output=logs/yastn-full-%j.out
#SBATCH --error=logs/yastn-full-%j.out
# YASTN 2.0 on the 60-spin YC6, singlet (2 S_z = 0) and triplet (2 S_z = 2) in one process, one H100, 4 cores, with
# its fastest setting from the pilot 4680780 (tensordot_policy no_fusion, SVD on the host: 22 s per sweep at D = 1200 against
# 32-34 s for the fused layouts).  Lanczos size ncv 3 (library and authors' default) and 5; then D = 2400 with ncv 3.
E=${EDC_ROOT}; B=$E/dmrg_gpu/code/bench/dmrg_gpu; C=$E/dmrg_levels/code/bench; cd $C; P=$E/venv_yastn/bin/python
export PYTHONDONTWRITEBYTECODE=1 YN_THREADS=4 YN_POLICY=no_fusion YN_SVD_ON_CPU=1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; hostname; date
for k in 3 5; do echo "== D = 1200, ncv $k"; t0=$(date +%s.%N)
  YN_KRYLOV=$k YN_DIMS=100,200,400,800,1200 $P yastn_kagome.py $B/bonds_60.txt 1200 torch cuda 0,2 18 | grep -v "^$" | cut -c1-220
  echo "whole process, wall: $(echo "$(date +%s.%N) - $t0" | bc) s"; date
done
echo "== D = 2400, ncv 3"; t0=$(date +%s.%N)
YN_KRYLOV=3 YN_DIMS=100,200,400,800,1600,2400 $P yastn_kagome.py $B/bonds_60.txt 2400 torch cuda 0,2 16 | grep -v "^$" | cut -c1-220
echo "whole process, wall: $(echo "$(date +%s.%N) - $t0" | bc) s"; date
