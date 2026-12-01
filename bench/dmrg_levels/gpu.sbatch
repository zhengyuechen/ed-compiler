#!/bin/bash
#SBATCH --job-name=dmrg-levels-gpu
#SBATCH --partition=general-gpu
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH --output=logs/gpu-%j.out
#SBATCH --error=logs/gpu-%j.out
# CPU engine against GPU v3 at three levels on the same saved input, the GPU half, one H100, 4 CPU cores
# (the setting of the v3 runs).  Per case "D:nup": make the state and the pass file with v3 (two warm-up sweeps + 3 at D),
# check the device product against the host product on this node, then time v3 at the three levels.  The CPU half
# (cpu.sbatch) reads the same files.
E=${EDC_ROOT}; B=$E/dmrg_levels; S=$B/states; R=$B/res; mkdir -p $S $R; cd $B/code/bench/dmrg_levels; P=$E/venv/bin/python
export PYTHONDONTWRITEBYTECODE=1 CUPY_CACHE_DIR=$E/cupy_cache EDC_CACHE=$B/edc_cache_gpu_$SLURM_JOB_ID OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; hostname; lscpu | grep "Model name"; date
for c in ${CASES:-1200:30 1200:31 2400:30 2400:31}; do D=${c%:*}; N=${c#*:}; T=D${D}_Sz$((N-30)); echo "== $T"
  EDC_DMRG_THREADS=4 $P levels.py make $D $N 0 $S/$T.state.npz $S/$T.pass.npz gpu3 3 || continue
  EDC_DMRG_THREADS=4 $P levels.py check $S/$T.state.npz $S/$T.pass.npz $R/check_$T.json
  $P levels.py run gpu3 $S/$T.state.npz $S/$T.pass.npz $R/gpu3_$T.json 123; date
done
ls -la $S $R; echo done
