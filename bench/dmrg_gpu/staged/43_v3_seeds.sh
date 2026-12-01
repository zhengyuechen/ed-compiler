export OPENBLAS_NUM_THREADS=1; cd ${EDC_ROOT}/dmrg_gpu/code/bench/dmrg_gpu
# v3d once more at D = 1200, S_z = 0 (its first run paid a one-time start-up of the device solver), then other random streams
bash job.sh 43_gpu3d_D1200_Sz0_again ${EDC_ROOT}/dmrg_gpu/../venv/bin/python bench60.py 1200 gpu3d 30 0 ${EDC_ROOT}/dmrg_gpu/res/r3_gpu3d_D1200_Sz0_again.json round3
for s in 1 2; do for v in gpu2 gpu3; do for nup in 30 31; do SEED=$s bash job.sh 43_${v}_D1200_Sz$((nup-30))_seed$s ${EDC_ROOT}/dmrg_gpu/../venv/bin/python bench60.py 1200 $v $nup 0 ${EDC_ROOT}/dmrg_gpu/res/r3_${v}_D1200_Sz$((nup-30))_seed$s.json round3; done; done; done
for v in gpu2 gpu3; do for nup in 30 31; do SEED=1 bash job.sh 43_${v}_D2400_Sz$((nup-30))_seed1 ${EDC_ROOT}/dmrg_gpu/../venv/bin/python bench60.py 2400 $v $nup 0 ${EDC_ROOT}/dmrg_gpu/res/r3_${v}_D2400_Sz$((nup-30))_seed1.json round3; done; done
