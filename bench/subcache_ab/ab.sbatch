#!/bin/bash
#SBATCH --job-name=subcache-ab
#SBATCH --partition=general-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=3:00:00
#SBATCH --account=<your-account>
#SBATCH --output=subcache-ab-%j.out
# Before/after on one H100: the reference job r2-q0-small (kq0.py, 8 tori, S_z = 0 and 1 scans, probes) run
# unchanged with EDC_CODE = base (da65813) or new (branch subengine-cache), cold (empty CUPY_CACHE_DIR) then warm, order
# A B B A; then the phase timing of the same scans and of the 36b scan (no solve except two blocks), warm.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export EDC_CACHE=${EDC_ROOT}/edc_cache
PY=${EDC_ROOT}/venv/bin/python
B=${EDC_ROOT}/subcache; SC=$B/scripts
KQ0=${EDC_ROOT}/bridge/tasks/r2-q0-test1/kq0.py
hostname; date --iso-8601=seconds; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader; lscpu | grep "Model name"
cat $B/base/COMMIT $B/new/COMMIT; md5sum $KQ0
TORI='[["24c","2,0,-2,4"],["24b","2,0,-3,4"],["30a","2,1,-2,4"],["30b","2,0,-2,5"],["12t","-1,2,-2,0"],["18t","-1,2,-3,0"],["24t","-1,2,-4,0"],["30t","5,0,-1,2"]]'
RUN=$PWD
rm -rf cc_base cc_new cc_pbase cc_pnew; mkdir cc_base cc_new cc_pbase cc_pnew
kq() {   # tree cache tag
    mkdir -p "job_$3"; local t0=$(date +%s.%N)
    ( cd "job_$3" && EDC_CODE=$B/$1 TASK_DIR=$PWD CUPY_CACHE_DIR=$PWD/../$2 $PY $KQ0 "{\"tori\": $TORI, \"sz1\": true}" > kq0.log 2>&1 )
    local t1=$(date +%s.%N); echo "kq0 $3: process wall $(awk -v a=$t0 -v b=$t1 'BEGIN{printf "%.2f", b-a}') s, result.json seconds $($PY -c "import json; print(round(json.load(open('job_$3/result.json'))['seconds'], 2))")"
}
echo "== whole job (kq0.py, r2-q0-small entry)"
kq base cc_base base_cold
kq new cc_new new_cold
kq new cc_new new_warm1
kq base cc_base base_warm1
kq base cc_base base_warm2
kq new cc_new new_warm2
echo "== phases, small tori, cold (fresh caches)"
CUPY_CACHE_DIR=$PWD/cc_pbase $PY $SC/gpu_phases.py $B/base phases_base_cold.json "{\"tori\": $TORI, \"sz1\": true}"
CUPY_CACHE_DIR=$PWD/cc_pnew $PY $SC/gpu_phases.py $B/new phases_new_cold.json "{\"tori\": $TORI, \"sz1\": true}"
echo "== phases, small tori, warm"
CUPY_CACHE_DIR=$PWD/cc_base $PY $SC/gpu_phases.py $B/base phases_base_warm.json "{\"tori\": $TORI, \"sz1\": true}"
CUPY_CACHE_DIR=$PWD/cc_new $PY $SC/gpu_phases.py $B/new phases_new_warm.json "{\"tori\": $TORI, \"sz1\": true}"
echo "== phases, 36b S_z = 0, warm (solve blocks 0 and 8 only); first a compile warm-up of the two 36b sources"
CUPY_CACHE_DIR=$PWD/cc_base $PY $SC/gpu_phases.py $B/base warm36b_base.json '{"tori": [["36b","3,0,-2,4"]], "sz1": false, "max_blocks": 9, "solve": false, "hv_reps": 0}'
CUPY_CACHE_DIR=$PWD/cc_new $PY $SC/gpu_phases.py $B/new warm36b_new.json '{"tori": [["36b","3,0,-2,4"]], "sz1": false, "max_blocks": 9, "solve": false, "hv_reps": 0}'
CUPY_CACHE_DIR=$PWD/cc_base $PY $SC/gpu_phases.py $B/base phases36b_base.json '{"tori": [["36b","3,0,-2,4"]], "sz1": false, "solve_blocks": [0, 8], "hv_reps": 5}'
CUPY_CACHE_DIR=$PWD/cc_new $PY $SC/gpu_phases.py $B/new phases36b_new.json '{"tori": [["36b","3,0,-2,4"]], "sz1": false, "solve_blocks": [0, 8], "hv_reps": 5}'
echo "== LayoutEngine 36d Gamma X0 flip=+1 (base; the constructor is unchanged on the branch)"
CUPY_CACHE_DIR=$PWD/cc_base $PY $SC/lay_prep.py $B/base lay_base.json reps=5 full=1
echo "== regression tests, branch tree (a failing test is rerun on the base tree)"
for t in "test_sub.py gpu" "test_sub_stored.py gpu" "test_sub_batch.py gpu" "test_sub_inc.py gpu" "test_partial.py gpu" "test_lattices.py" "test_lattices_gpu.py" \
         "test_hubbard_sym.py gpu" "test_sectors_named.py" "test_conjugate.py" "test_glayout.py gpu quick" "test_retune.py gpu" "test_levels.py gpu" \
         "test_measure.py gpu" "test_replay.py" "test_probe.py" "test_levels_bound.py" "test_hubbard_lattices.py" "test_corr.py"; do
    set -- $t; script=$1; name=${script%.py}; shift
    for tree in new base; do
        t0=$(date +%s); rc=0
        ( cd $B/$tree && CUPY_CACHE_DIR=$RUN/cc_new timeout 1200 $PY $script "$@" ) > test_${tree}_$name.log 2>&1 || rc=$?
        echo "TEST $tree $name args=[$*] rc=$rc $(( $(date +%s)-t0 )) s"
        [[ $rc == 0 ]] && break
    done
done
date --iso-8601=seconds
