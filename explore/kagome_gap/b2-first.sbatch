#!/bin/bash
#SBATCH --job-name=kg-b2-first
#SBATCH --partition=general-cpu
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=120G
#SBATCH --time=06:00:00
#SBATCH --output=logs/b2-first-%j.out
#SBATCH --error=logs/b2-first-%j.err
# Kagome DMRG project, first pass with block2 (S_z labels): several low levels of the 16-site YC4
# and 24-site YC6 cylinders against exact numbers, then 60 sites (YC6, 7 rings) at D = 800 with two seeds.
D=${EDC_ROOT}; W=$D/kagome_gap; cd $W/code
export PIP_CACHE_DIR=$D/cache/pip OMP_NUM_THREADS=32 MKL_NUM_THREADS=32 B2_SCRATCH=$W/b2tmp
if [ ! -x $W/venv_b2/bin/python ]; then $D/venv/bin/python -m venv $W/venv_b2 && $W/venv_b2/bin/pip -q install block2 numpy scipy; fi
P=$W/venv_b2/bin/python; hostname; date; $P -c "import block2; print('block2 ok')"
$P b2_triplets.py yc4_3rings.json 400 3,6 $W/out/yc4_16_D400.json 32 0 16; date
$P b2_triplets.py yc6_3rings.json 600 2,4 $W/out/yc6_24_D600.json 32 0 16; date
$P b2_triplets.py yc6_7rings.json 800 1,4 $W/out/yc6_60_D800_s0.json 32 0 16; date
$P b2_triplets.py yc6_7rings.json 800 1,4 $W/out/yc6_60_D800_s1.json 32 1 16; date
