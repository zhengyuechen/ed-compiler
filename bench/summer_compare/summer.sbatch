#!/bin/bash
#SBATCH --job-name=summer-dmrg
#SBATCH --partition=general-cpu
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --exclusive
#SBATCH --mem=200G
#SBATCH --time=02:00:00
#SBATCH --output=logs/summer-%j.out
#SBATCH --error=logs/summer-%j.out
# Summer methods against ed-compiler on one bond list (24-spin kagome YC6 cylinder, bonds_24.txt), whole exclusive node.
#  ED, 1 thread (core 0): SciPy sparse S_z sector + eigsh against edc.Engine (S_z; on the fly and stored) and edc_k.KEngine
#  (S_z + momentum around the cylinder).  DMRG, 8 threads (cores 0-7): TeNPy two-site (S_z) at chi 300/600/1200 against
#  our CPU layer DMRG (S_z, momentum) at D 300/600/1200, K = 0; K = 1, 2 at D = 600 and 1200 for the cost of finding K.
E=${EDC_ROOT}; B=$E/summer; J=$SLURM_JOB_ID; R=$B/res/$J; mkdir -p $R; cd $B/code/bench/summer_compare
export PYTHONDONTWRITEBYTECODE=1 OMP_PROC_BIND=false
hostname; lscpu | grep -E "Model name|^CPU\(s\)"; date
cp $B/res/4685221/ed.json $R/ed.json    # ED part of job 4685221 (its DMRG files were lost: output cut by head)
echo "== DMRG, 8 threads"
for c in 300 600 1200; do
  taskset -c 0-7 env OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 $E/venv_tenpy/bin/python dmrg_compare.py tenpy $c bonds_24.txt $R/tenpy_$c.json; date
  taskset -c 0-7 env EDC_DMRG_THREADS=8 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 EDC_CACHE=$B/cache_$J $E/venv/bin/python dmrg_compare.py ours $c 0 $R/ours_${c}_K0.json; date
done
for c in 600 1200; do for K in 1 2; do
  taskset -c 0-7 env EDC_DMRG_THREADS=8 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 EDC_CACHE=$B/cache_$J $E/venv/bin/python dmrg_compare.py ours $c $K $R/ours_${c}_K$K.json
done; done; date; echo done
