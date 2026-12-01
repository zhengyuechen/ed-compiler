cd ${EDC_ROOT}/dmrg_gpu/code/bench/dmrg_gpu; export JULIA_DEPOT_PATH=${EDC_ROOT}/dmrg_gpu/julia/depot
# T2 (the best schedule at D = 1200: ramp, decaying noise, eigsolve_krylovdim 6, maxiter 2) at D = 2400
ITN_DIMS=100,200,400,800,1600,2400 ITN_NOISE=1e-5,1e-6,1e-7,1e-8,1e-9,1e-10,0 ITN_CUTOFF=1e-10 ITN_KRYLOV=6 ITN_MAXITER=2 bash job.sh 21_it_T2_D2400 ${EDC_ROOT}/dmrg_gpu/julia/bin/julia --startup-file=no itensor_kagome.jl bonds_60.txt 2400 dense gpu 0 12
