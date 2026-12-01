#!/bin/bash
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h100:1
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out
# Kagome gap stage 4: runs the stage4.py lines of the command file $CMD (sbatch --export=ALL,CMD=...) on one H100
# with the frozen engine dmrg_gpu/v3gr (or $ENGINE, e.g. v3gs = the same engine with the single-end option of stage4.py).
# 2026-11-25: new jobs use cls=1slab; until a frozen folder carries stage4.py with that default, run ENGINE=v3g_1slab
# with cls=1slab written in the command lines (frozen folders keep their own stage4.py defaults, so old jobs reproduce).
# Partition, CPUs, memory and time are given at submission.
D=${EDC_ROOT}; W=$D/kagome_gap; V=$D/dmrg_gpu/${ENGINE:-v3gr}; P=$D/venv/bin/python; J=$SLURM_JOB_ID
SRC=$W/states; ST=$W/states/s4; O=$W/out/s4; S="$P $V/explore/kagome_gap/stage4.py $V"
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 EDC_CACHE=$D/dmrg_gpu/edc_cache CUPY_CACHE_DIR=$D/cupy_cache
mkdir -p $ST $O; hostname; nvidia-smi --query-gpu=uuid,name,memory.total --format=csv,noheader; cat $V/FROZEN_AT; echo "commands: $CMD"; date
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > $W/logs/$SLURM_JOB_NAME-$J.smi & SMI=$!
mapfile -t LINES < $CMD                                              # read the whole command file first: a re-sync of s4jobs during
for line in "${LINES[@]}"; do                                        # the job replaced the open file once ("Stale file handle")
  [ -z "$line" ] && continue; [[ "$line" == \#* ]] && continue
  echo "== $line"; eval "$line"; echo "exit $? | device memory peak so far $(sort -n $W/logs/$SLURM_JOB_NAME-$J.smi | tail -1) MiB | $(date)"
done
kill $SMI; date
