#!/bin/bash
#SBATCH --job-name=rsp-tail
#SBATCH --partition=general-short
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:h100:2
#SBATCH --mem=190G
#SBATCH --time=00:30:00
#SBATCH --output=logs/rsp-tail-%j.out
# YC8 10 rings D=3000 with a schedule that keeps a small expansion in the last sweeps (single-layer DMRG cannot change a
# bond space without it): one card (seed 0), then two cards (cutsweep with and without the left rank's last solve).
source ${EDC_ROOT}/code_mgpu_dmrg/bench/dmrg_gpu/mgpu/job.sh
cd "$run"; AL=alphas=1e-2,1e-2,1e-3,1e-3,1e-4,1e-5,1e-6,1e-7,1e-7,1e-8,1e-8
one() { local p=$1 tag=$2; shift 2; local pos=("${@:1:5}"); shift 5
        ranks $p $py $drv rsp "${pos[@]}" $tag "$@" > $tag.log 2>&1 || { tail -30 $tag.log; return 1; }; grep "done" $tag.log; }
$py $drv serial 10 4 3000 58 0 serial_tail_L10_D3000.json $AL > serial_tail_L10_D3000.log 2>&1; tail -n 2 serial_tail_L10_D3000.log
one 2 p2cs0_tail_L10_D3000 10 4 3000 58 0 bounds=9 cutsweep=1 lrsolve=0 $AL
one 2 p2_tail_L10_D3000 10 4 3000 58 0 bounds=9 $AL
