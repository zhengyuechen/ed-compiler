# YC8 128 spins, D = 2400, S_z = 1, K = 1: the final state O2 of the continued orthogonal search.  First its
# overlap and Hamiltonian element with C alone ("re-found C or a new candidate"), then its exact mirror image and
# the eleven-state subspace (A, A', C, random, random', N, N', O30, O30', O2, O2'); old pairs copied from a test run.
$RZ 11 4 $R/ritz128_C_O2.json $ST/n128_K1_C_4683696_Sz1_K1_C0.npz $W/states/s4track/o128_B2_4690313.npz
$MI 11 4 $M $W/states/s4track/o128_B2_4690313.npz
$RZ 11 4 $R/ritz128_K1_11.json mirror prior=$W/out/s4/s4-sub128d-4685982/ritz128_K1_9.json $ST/c128_K1_4684114_n128_K1_A_4683348_Sz1_K1_A0.npz $M/c128_K1_4684114_n128_K1_A_4683348_Sz1_K1_A0_M.npz $ST/n128_K1_C_4683696_Sz1_K1_C0.npz $ST/c128_K1_4684114_n128_K1_random_4683696_Sz1_K1_random0.npz $M/c128_K1_4684114_n128_K1_random_4683696_Sz1_K1_random0_M.npz $W/states/s4track/t128_B_4685286.npz $M/t128_B_4685286_M.npz $W/states/s4track/o128_B_4685752.npz $M/o128_B_4685752_M.npz $W/states/s4track/o128_B2_4690313.npz $M/o128_B2_4690313_M.npz
