#!/bin/bash
#SBATCH --job-name=rsp-serial
#SBATCH --partition=general-short
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:h100:2
#SBATCH --mem=190G
#SBATCH --time=00:30:00
#SBATCH --output=logs/rsp-serial-%j.out
# One-card references, two at once (seed 0 on card 0, seed 1 on card 1; the same host load as a two-rank run).
# Args: Lx c D nup K [rsp_run.py options]; no new sweep after 1500 s (30-minute partition).
source ${EDC_ROOT}/code_mgpu_dmrg/bench/dmrg_gpu/mgpu/job.sh
cd "$run"; Lx=$1; c=$2; D=$3; nup=$4; K=$5; shift 5
for s in 0 1; do
  CUDA_VISIBLE_DEVICES=$s $py $drv serial $Lx $c $D $nup $K serial_L${Lx}_D${D}_s$s.json seed=$s deadline=1500 "$@" > serial_L${Lx}_D${D}_s$s.log 2>&1 &
done
wait; tail -n 3 serial_*.log
