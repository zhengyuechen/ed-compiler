#!/bin/bash
#SBATCH --job-name=rsp-par
#SBATCH --partition=general-short
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:h100:2
#SBATCH --mem=190G
#SBATCH --time=00:30:00
#SBATCH --output=logs/rsp-par-%j.out
# p ranks = --ntasks = cards (submit with --ntasks=4 --gres=gpu:h100:4 --mem=380G --time=00:30:00 for four).
# Args: Lx c D nup K [options of rsp_run.py rsp]; TAG names the output.
source ${EDC_ROOT}/code_mgpu_dmrg/bench/dmrg_gpu/mgpu/job.sh
cd "$run"; tag=${TAG:-rsp}; nvidia-smi topo -m
Lx=$1; c=$2; D=$3; nup=$4; K=$5; shift 5
ranks $SLURM_NTASKS $py $drv rsp $Lx $c $D $nup $K $tag "$@" > $tag.log 2>&1 || { tail -50 $tag.log; exit 1; }
grep -E "cut|setup|done|sweep" $tag.log | tail -40
