export OPENBLAS_NUM_THREADS=1; cd ${EDC_ROOT}/dmrg_gpu/code/bench/dmrg_gpu
bash job.sh 45_ready_rank ${EDC_ROOT}/dmrg_gpu/../venv/bin/python check_ready_rank.py ${EDC_ROOT}/dmrg_gpu/res/check_ready_rank.json
