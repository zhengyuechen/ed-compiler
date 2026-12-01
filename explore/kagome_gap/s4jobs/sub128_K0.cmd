# 128 spins, S_z = 1, K = 0, D = 2400: the end-lengthened run has the energy (5e-6) and the
# layer profile of the stored two-sided state C but overlap -0.006 with it.  Subspace of C, that state and the one-sided A0,
# each with its exact mirror image.
$MI 11 4 $M $ST/n128_K0_C_4683697_Sz1_K0_C0.npz $W/states/s4track/t128_K0_endL_4704599.npz $ST/n128_K0_A_4683697_Sz1_K0_A0.npz
$RZ 11 4 $R/ritz128_K0.json mirror $ST/n128_K0_C_4683697_Sz1_K0_C0.npz $M/n128_K0_C_4683697_Sz1_K0_C0_M.npz $W/states/s4track/t128_K0_endL_4704599.npz $M/t128_K0_endL_4704599_M.npz $ST/n128_K0_A_4683697_Sz1_K0_A0.npz $M/n128_K0_A_4683697_Sz1_K0_A0_M.npz
