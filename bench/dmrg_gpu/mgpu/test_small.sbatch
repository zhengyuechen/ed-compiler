#!/bin/bash
#SBATCH --job-name=rsp-test
#SBATCH --partition=general-short
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:h100:2
#SBATCH --mem=150G
#SBATCH --time=00:20:00
#SBATCH --output=logs/rsp-test-%j.out
# Logic tests on two cards (neighbouring ranks always on different cards, so the links are CUDA IPC):
#   serial and p=2 on YC8 5 rings D=400; serial and p=4 (two ranks per card) on YC8 10 rings D=300.
# The energies at the end must agree with the serial run of the same engine and D.
source ${EDC_ROOT}/code_mgpu_dmrg/bench/dmrg_gpu/mgpu/job.sh
cd "$run"; nvidia-smi topo -m
$py $drv serial 5 4 400 28 0 s5_D400.json > s5_D400.log 2>&1; tail -2 s5_D400.log
ranks 2 $py $drv rsp 5 4 400 28 0 p2_5_D400 > p2_5_D400.log 2>&1 || { tail -40 p2_5_D400.log; exit 1; }
grep -E "cut|setup|done|links" p2_5_D400.log | tail -14
$py $drv serial 10 4 300 58 0 s10_D300.json > s10_D300.log 2>&1; tail -2 s10_D300.log
ranks 4 $py $drv rsp 10 4 300 58 0 p4_10_D300 > p4_10_D300.log 2>&1 || { tail -40 p4_10_D300.log; exit 1; }
grep -E "cut|setup|done|links" p4_10_D300.log | tail -24
$py $tree/bench/dmrg_gpu/mgpu/rsp_assess.py s5_D400.json -- p2_5_D400
$py $tree/bench/dmrg_gpu/mgpu/rsp_assess.py s10_D300.json -- p4_10_D300
