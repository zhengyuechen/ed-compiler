# YC8 128 spins, D = 2400, S_z = 1, K = 1: the subspace {A, A', C} of a test run enlarged by the continued random-start
# state and its mirror image; energies and pairs of the three old states are copied from that job's output.
$MI 11 4 $M $ST/c128_K1_4684114_n128_K1_random_4683696_Sz1_K1_random0.npz
$RZ 11 4 $R/ritz128_K1_5.json mirror prior=$W/out/s4/s4-sub128-4684720/ritz128_K1.json $ST/c128_K1_4684114_n128_K1_A_4683348_Sz1_K1_A0.npz $M/c128_K1_4684114_n128_K1_A_4683348_Sz1_K1_A0_M.npz $ST/n128_K1_C_4683696_Sz1_K1_C0.npz $ST/c128_K1_4684114_n128_K1_random_4683696_Sz1_K1_random0.npz $M/c128_K1_4684114_n128_K1_random_4683696_Sz1_K1_random0_M.npz
