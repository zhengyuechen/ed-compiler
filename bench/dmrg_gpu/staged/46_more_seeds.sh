export OPENBLAS_NUM_THREADS=1; cd ${EDC_ROOT}/dmrg_gpu/code/bench/dmrg_gpu
# v3d once more at D = 2400, S_z = 0 (21 s of factorisation against 8.5 s at S_z = 1: start-up or sector?), then more random streams
# at D = 2400: fixed v3 (seed 2) and the selector reusing its choice file (seeds 1, 2)
bash job.sh 46_gpu3d_D2400_Sz0_again ${EDC_ROOT}/dmrg_gpu/../venv/bin/python bench60.py 2400 gpu3d 30 0 ${EDC_ROOT}/dmrg_gpu/res/r3_gpu3d_D2400_Sz0_again.json round3
for nup in 30 31; do for s in 1 2; do
  SEED=$s DMRG_SELECT_CACHE=${EDC_ROOT}/dmrg_gpu/res/sel/D2400_Sz$((nup-30)).json bash job.sh 46_gpu3s_D2400_Sz$((nup-30))_reuse_seed$s ${EDC_ROOT}/dmrg_gpu/../venv/bin/python bench60.py 2400 gpu3s $nup 0 ${EDC_ROOT}/dmrg_gpu/res/r3_gpu3s_D2400_Sz$((nup-30))_reuse_seed$s.json reuse
done; SEED=2 bash job.sh 46_gpu3_D2400_Sz$((nup-30))_seed2 ${EDC_ROOT}/dmrg_gpu/../venv/bin/python bench60.py 2400 gpu3 $nup 0 ${EDC_ROOT}/dmrg_gpu/res/r3_gpu3_D2400_Sz$((nup-30))_seed2.json round3; done
