#!/bin/bash
#SBATCH --job-name=rsp-var
#SBATCH --partition=general-short
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:h100:2
#SBATCH --mem=190G
#SBATCH --time=00:30:00
#SBATCH --output=logs/rsp-var-%j.out
# Convergence of the parallel variants against the serial run at the same D (small and medium cases):
#   base | nserial=2 (D/4 and D/2 serial) | cutsweep=1 (bond enriched from both sides at a cut) | both
source ${EDC_ROOT}/code_mgpu_dmrg/bench/dmrg_gpu/mgpu/job.sh
cd "$run"
one() { local p=$1 tag=$2; shift 2; ranks $p $py $drv rsp "$@" $tag ${OPT:-} > $tag.log 2>&1 || { tail -30 $tag.log; return 1; }; }
$py $drv serial 5 4 400 28 0 s5.json > s5.log 2>&1
OPT= one 2 p2_5_base 5 4 400 28 0; OPT=nserial=2 one 2 p2_5_ns2 5 4 400 28 0; OPT=cutsweep=1 one 2 p2_5_cs 5 4 400 28 0; OPT="nserial=2 cutsweep=1" one 2 p2_5_both 5 4 400 28 0
$py $tree/bench/dmrg_gpu/mgpu/rsp_assess.py s5.json -- p2_5_base p2_5_ns2 p2_5_cs p2_5_both | head -9
$py $drv serial 10 4 300 58 0 s10.json > s10.log 2>&1
OPT= one 4 p4_10_base 10 4 300 58 0; OPT=nserial=2 one 4 p4_10_ns2 10 4 300 58 0; OPT=cutsweep=1 one 4 p4_10_cs 10 4 300 58 0; OPT="nserial=2 cutsweep=1" one 4 p4_10_both 10 4 300 58 0
$py $tree/bench/dmrg_gpu/mgpu/rsp_assess.py s10.json -- p4_10_base p4_10_ns2 p4_10_cs p4_10_both | head -9
$py $drv serial 10 4 1200 58 0 s10_1200.json > s10_1200.log 2>&1
OPT= one 2 p2_10_1200_base 10 4 1200 58 0; OPT=cutsweep=1 one 2 p2_10_1200_cs 10 4 1200 58 0; OPT="nserial=2 cutsweep=1" one 2 p2_10_1200_both 10 4 1200 58 0
OPT="nserial=3 cutsweep=1" one 2 p2_10_1200_ns3cs 10 4 1200 58 0
$py $tree/bench/dmrg_gpu/mgpu/rsp_assess.py s10_1200.json -- p2_10_1200_base p2_10_1200_cs p2_10_1200_both p2_10_1200_ns3cs | head -10
