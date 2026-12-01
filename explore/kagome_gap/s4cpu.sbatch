#!/bin/bash
#SBATCH --account=<your-account>
#SBATCH --partition=general-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out
# Kagome gap stage 4: mirror images, subspaces and end-block matrices on the host engine, frozen copy
# dmrg_gpu/v3gs.  Runs the lines of the command file $CMD; $MI = mirror_states.py, $RZ = ritz.py (mirror-pair reuse),
# $BM = bond_matrix.py (S, H and the left end block B_L, every pair), $R = result dir.
D=${EDC_ROOT}; W=$D/kagome_gap; V=$D/dmrg_gpu/${ENGINE:-v3gs}; P=$D/venv/bin/python; J=$SLURM_JOB_ID
SRC=$W/states; ST=$W/states/s4; M=$W/states/s4/mirror; R=$W/out/s4/$SLURM_JOB_NAME-$J; mkdir -p $M $R
export PYTHONDONTWRITEBYTECODE=1 EDC_CACHE=$D/dmrg_gpu/edc_cache_cpu EDC_DMRG_THREADS=16 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16
cd $V; MI="$P explore/second_state/mirror_states.py"; RZ="$P explore/second_state/ritz.py"; BM="$P explore/second_state/bond_matrix.py"
hostname; lscpu | grep "Model name"; cat $V/FROZEN_AT; echo "commands: $CMD"; date
mapfile -t LINES < $CMD                                              # read the whole command file first: a re-sync of s4jobs during
for line in "${LINES[@]}"; do                                        # the job replaced the open file once ("Stale file handle")
  [ -z "$line" ] && continue; [[ "$line" == \#* ]] && continue
  echo "== $line"; eval "$line"; echo "exit $? | $(date)"
done
