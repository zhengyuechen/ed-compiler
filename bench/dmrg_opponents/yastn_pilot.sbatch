#!/bin/bash
#SBATCH --job-name=dmrg-yastn-pilot
#SBATCH --partition=general-gpu
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=logs/yastn-pilot-%j.out
#SBATCH --error=logs/yastn-pilot-%j.out
# YASTN 2.0 (torch on CUDA, U(1) S_z) as an opponent on the 60-spin YC6, one H100, 4 cores.
# 1. 18 spins against ED (-7.7008599026, -7.4423397445).  2. Which of its settings is fastest on this card: the three
# contraction layouts (tensordot_policy) with the SVD on the host (the authors' way) and on the device, on a short ramp
# to D = 1200 in S_z = 0 (each run capped at 12 minutes).  The full runs follow in another job with the best setting.
E=${EDC_ROOT}; B=$E/dmrg_gpu/code/bench/dmrg_gpu; C=$E/dmrg_levels/code/bench; cd $C; P=$E/venv_yastn/bin/python
export PYTHONDONTWRITEBYTECODE=1 YN_THREADS=4
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; hostname; date
$P -c "import torch; print('torch', torch.__version__, 'cuda available', torch.cuda.is_available())" || exit 1
echo "== 18 spins"; YN_KRYLOV=6 YN_DIMS=64,128,256,512 timeout 600 $P yastn_kagome.py $B/bonds_18.txt 512 torch cuda 0,2 40 | grep -E "^(startup|summary|energies|gap|YASTN|  sweep (40| 1 ))|WARNING|Error" | cut -c1-200; date
for pol in no_fusion fuse_to_matrix fuse_contracted; do for cpu in 1 0; do
  echo "== 60 spins, $pol, svd_on_cpu $cpu"
  YN_POLICY=$pol YN_SVD_ON_CPU=$cpu YN_DIMS=100,200,400,800,1200 timeout 720 $P yastn_kagome.py $B/bonds_60.txt 1200 torch cuda 0 7 | grep -E "sweep|summary|startup|YASTN|WARNING|Error|Traceback" | cut -c1-200; date
done; done
echo done
