#!/bin/bash
#SBATCH --job-name=rsp-serial
#SBATCH --partition=general-gpu
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH --output=logs/rsp-serial-%j.out
# One-card reference: rsp_run.py serial Lx c D nup K (args), engine and schedule as in the parallel runs.
source ${EDC_ROOT}/code_mgpu_dmrg/bench/dmrg_gpu/mgpu/job.sh
cd "$run"; tag=${TAG:-serial}
$py $drv serial "$@" $tag.json ${EXTRA:-} > $tag.log 2>&1; tail -3 $tag.log
