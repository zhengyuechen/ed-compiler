#!/bin/bash
#SBATCH --job-name=rsp-p2
#SBATCH --partition=general-short
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:h100:2
#SBATCH --mem=190G
#SBATCH --time=00:30:00
#SBATCH --output=logs/rsp-p2-%j.out
# Two-card timing runs with the two-sided cut (cutsweep=1): YC8 10 rings D=3000 (one-card pair: a test run) and
# YC8 16 rings D=3200 (one-card pair: serial2.sbatch 16 4 3200 94 0 sweeps=11); then a four-rank convergence check on
# the same two cards (two ranks per card, not a timing) at D=1200.
source ${EDC_ROOT}/code_mgpu_dmrg/bench/dmrg_gpu/mgpu/job.sh
cd "$run"
one() { local p=$1 tag=$2; shift 2; local pos=("${@:1:5}"); shift 5
        ranks $p $py $drv rsp "${pos[@]}" $tag "$@" > $tag.log 2>&1 || { tail -30 $tag.log; return 1; }; grep "done" $tag.log; }
one 2 p2cs_L10_D3000 10 4 3000 58 0 bounds=9 sweeps=11 cutsweep=1
one 2 p2cs_L16_D3200 16 4 3200 94 0 bounds=15 sweeps=11 cutsweep=1
one 2 p2cs0_L10_D3000 10 4 3000 58 0 bounds=9 sweeps=11 cutsweep=1 lrsolve=0
one 4 p4cs_L10_D1200 10 4 1200 58 0 sweeps=11 cutsweep=1
one 2 p2cs_L10_D1200 10 4 1200 58 0 sweeps=11 cutsweep=1
