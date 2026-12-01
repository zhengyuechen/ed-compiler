#!/bin/bash
#SBATCH --job-name=dmrg-itn-gap
#SBATCH --partition=general-gpu
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=logs/itn-%j.out
#SBATCH --error=logs/itn-%j.out
# ITensorMPS.jl + CUDA, singlet and triplet of the 60-spin YC6 in one process, one H100, 4 cores, the tuned
# schedule T2 of.  First the 18-spin cylinder against ED (-7.7008599026, -7.4423397445), then D = 1200 and D = 2400.
E=${EDC_ROOT}; B=$E/dmrg_gpu; C=$E/dmrg_levels/code/bench; cd $C
export JULIA_DEPOT_PATH=$B/julia/depot JULIA_NUM_THREADS=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4; J="$B/julia/bin/julia --startup-file=no"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; hostname; date
echo "== 18 spins"; ITN_DIMS=64,128,256 ITN_NOISE=1e-5,1e-7,0 $J itensor_gap.jl $B/code/bench/dmrg_gpu/bonds_18.txt 256 gpu 8 both || exit 1; date
for D in ${DS:-1200 2400}; do
  if [ $D = 1200 ]; then dims=100,200,400,800,1200; n=16; else dims=100,200,400,800,1600,2400; n=12; fi
  echo "== 60 spins, D = $D"; t0=$(date +%s.%N)
  ITN_DIMS=$dims $J itensor_gap.jl $B/code/bench/dmrg_gpu/bonds_60.txt $D gpu $n both
  echo "whole process, wall: $(echo "$(date +%s.%N) - $t0" | bc) s"; date
done
