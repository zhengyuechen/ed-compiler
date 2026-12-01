export OPENBLAS_NUM_THREADS=1; cd ${EDC_ROOT}/dmrg_gpu/code/bench/dmrg_gpu
for v in gpu3 gpu3d; do bash job.sh 40_small_$v ${EDC_ROOT}/dmrg_gpu/../venv/bin/python check_small.py ${EDC_ROOT}/dmrg_gpu/res/check_small_$v.json $v; done
