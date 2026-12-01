export OPENBLAS_NUM_THREADS=1; cd ${EDC_ROOT}/dmrg_gpu/code/bench/dmrg_gpu
# selector (v3s): ED check, one untimed start-up run (compiles the kernels it adds), then per problem a run with an empty
# choice file (tunes) and a run that reuses that file; D = 2400 first
C=${EDC_ROOT}/dmrg_gpu/res/sel; rm -rf $C; mkdir -p $C
bash job.sh 44_small_gpu3s ${EDC_ROOT}/dmrg_gpu/../venv/bin/python check_small.py ${EDC_ROOT}/dmrg_gpu/res/check_small_gpu3s.json gpu3s
DMRG_SELECT_CACHE=$C/startup.json bash job.sh 44_gpu3s_startup ${EDC_ROOT}/dmrg_gpu/../venv/bin/python bench60.py 600 gpu3s 30 0 ${EDC_ROOT}/dmrg_gpu/res/r3_gpu3s_D600_startup.json startup
for D in 2400 1200; do for nup in 30 31; do for pass in tune reuse; do
  DMRG_SELECT_CACHE=$C/D${D}_Sz$((nup-30)).json bash job.sh 44_gpu3s_D${D}_Sz$((nup-30))_$pass ${EDC_ROOT}/dmrg_gpu/../venv/bin/python bench60.py $D gpu3s $nup 0 ${EDC_ROOT}/dmrg_gpu/res/r3_gpu3s_D${D}_Sz$((nup-30))_$pass.json $pass
done; done; done
