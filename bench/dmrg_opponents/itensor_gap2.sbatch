#!/bin/bash
#SBATCH --job-name=dmrg-itn-trip
#SBATCH --partition=general-gpu
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH --output=logs/itn2-%j.out
#SBATCH --error=logs/itn2-%j.out
# ITensor triplet, second setting: a test run started the triplet (ground state of H + (S_z - 1)^2, dense) from a
# random MPS of mixed S_z; after 12 sweeps at D = 2400 it was still 2.4e-4 above the reference.  Here the start is a product
# state with S_z = 1, so the state stays in that sector exactly.  18 spins against ED first, then 60 spins at D = 2400.
E=${EDC_ROOT}; B=$E/dmrg_gpu; C=$E/dmrg_levels/code/bench; cd $C
export JULIA_DEPOT_PATH=$B/julia/depot JULIA_NUM_THREADS=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 ITN_TINIT=product; J="$B/julia/bin/julia --startup-file=no"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; hostname; date
echo "== 18 spins"; ITN_DIMS=64,128,256 ITN_NOISE=1e-5,1e-7,0 $J itensor_gap.jl $B/code/bench/dmrg_gpu/bonds_18.txt 256 gpu 8 triplet || exit 1; date
echo "== 60 spins, D = 2400"; ITN_DIMS=100,200,400,800,1600,2400 $J itensor_gap.jl $B/code/bench/dmrg_gpu/bonds_60.txt 2400 gpu 14 triplet; date
