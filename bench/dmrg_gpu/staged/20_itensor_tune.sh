# ITensorMPS + CUDA on problem B, tuning (after round 2). Not yet run. Move into dmrg_gpu/q/ when a worker holds the GPU.
# Each run: dense (no symmetry; on this GPU faster than block-sparse), S_z = 0, the same bond list; the energy of
# every sweep is printed, the time to an error of 1e-3 / 3e-4 / 1e-4 against -26.64456 is read from it.
B=${EDC_ROOT}/dmrg_gpu; J="$B/julia/bin/julia --startup-file=no"; cd $B/code/bench/dmrg_gpu; export JULIA_DEPOT_PATH=$B/julia/depot
# T1 gradual ramp of the bond dimension with decaying noise (the pattern of the ITensor examples), cutoff 1e-10
ITN_DIMS=100,200,400,800,1200 ITN_NOISE=1e-5,1e-6,1e-7,1e-8,1e-9,1e-10,0 ITN_CUTOFF=1e-10 bash job.sh 20_it_T1_D1200 $J itensor_kagome.jl bonds_60.txt 1200 dense gpu 0 16
# T2 = T1 with a larger local Krylov space
ITN_DIMS=100,200,400,800,1200 ITN_NOISE=1e-5,1e-6,1e-7,1e-8,1e-9,1e-10,0 ITN_CUTOFF=1e-10 ITN_KRYLOV=6 ITN_MAXITER=2 bash job.sh 20_it_T2_D1200 $J itensor_kagome.jl bonds_60.txt 1200 dense gpu 0 16
# T3 = T1 without noise after the ramp (noise off from sweep 6)
ITN_DIMS=100,200,400,800,1200 ITN_NOISE=1e-5,1e-6,1e-7,1e-8,1e-9,0 ITN_CUTOFF=1e-10 bash job.sh 20_it_T3_D1200 $J itensor_kagome.jl bonds_60.txt 1200 dense gpu 0 16
