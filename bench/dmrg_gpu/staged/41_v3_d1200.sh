export OPENBLAS_NUM_THREADS=1; cd ${EDC_ROOT}/dmrg_gpu/code/bench/dmrg_gpu
for v in gpu2 gpu3 gpu3d; do for nup in 30 31; do bash job.sh 41_${v}_D1200_Sz$((nup-30)) ${EDC_ROOT}/dmrg_gpu/../venv/bin/python bench60.py 1200 $v $nup 0 ${EDC_ROOT}/dmrg_gpu/res/r3_${v}_D1200_Sz$((nup-30)).json round3; done; done
