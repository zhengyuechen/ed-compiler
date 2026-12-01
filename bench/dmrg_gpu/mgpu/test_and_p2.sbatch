#!/bin/bash
#SBATCH --job-name=rsp-tp2
#SBATCH --partition=general-short
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:h100:2
#SBATCH --mem=190G
#SBATCH --time=00:30:00
#SBATCH --output=logs/rsp-tp2-%j.out
# test_small.sbatch (logic checks on two cards), then the two-card timing run given by the arguments
# (Lx c D nup K [rsp_run.py rsp options]) under the name TAG.
set -euo pipefail
src=${EDC_ROOT}/code_mgpu_dmrg/bench/dmrg_gpu/mgpu
bash <(sed -n '/^source/,$p' $src/test_small.sbatch)
source $src/job.sh; cd "$run"; tag=${TAG:-rsp2}
Lx=$1; c=$2; D=$3; nup=$4; K=$5; shift 5
ranks 2 $py $drv rsp $Lx $c $D $nup $K $tag "$@" > $tag.log 2>&1 || { tail -50 $tag.log; exit 1; }
grep -E "cut|setup|done|sweep" $tag.log | tail -40
