# YC8 128 spins, D = 2400, S_z = 1, K = 1: the new one-sided state N reached by the lengthened 104-spin B and A (a test run;
# peaks on layers 3 and 5, overlap with A 0.005) with its exact mirror image, added to the five stored candidates
# (A, A', C, random, random'); old energies and pairs copied from a test run.
$MI 11 4 $M $W/states/s4track/t128_B_4685286.npz
$RZ 11 4 $R/ritz128_K1_7.json mirror prior=$W/out/s4/s4-sub128b-4684827/ritz128_K1_5.json $ST/c128_K1_4684114_n128_K1_A_4683348_Sz1_K1_A0.npz $M/c128_K1_4684114_n128_K1_A_4683348_Sz1_K1_A0_M.npz $ST/n128_K1_C_4683696_Sz1_K1_C0.npz $ST/c128_K1_4684114_n128_K1_random_4683696_Sz1_K1_random0.npz $M/c128_K1_4684114_n128_K1_random_4683696_Sz1_K1_random0_M.npz $W/states/s4track/t128_B_4685286.npz $M/t128_B_4685286_M.npz
