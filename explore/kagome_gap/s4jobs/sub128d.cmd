# YC8 128 spins, D = 2400, S_z = 1, K = 1: the state of the orthogonal search (from the lengthened B, with A, A', N,
# N' projected out) and its exact mirror image, added to the seven stored candidates (A, A', C, random, random', N, N'); old
# energies and pairs copied from a test run.  First question: how large is its overlap with C, and what are
# its energy in the original Hamiltonian and its profile.
$MI 11 4 $M $W/states/s4track/o128_B_4685752.npz
$RZ 11 4 $R/ritz128_K1_9.json mirror prior=$W/out/s4/s4-sub128c-4685749/ritz128_K1_7.json $ST/c128_K1_4684114_n128_K1_A_4683348_Sz1_K1_A0.npz $M/c128_K1_4684114_n128_K1_A_4683348_Sz1_K1_A0_M.npz $ST/n128_K1_C_4683696_Sz1_K1_C0.npz $ST/c128_K1_4684114_n128_K1_random_4683696_Sz1_K1_random0.npz $M/c128_K1_4684114_n128_K1_random_4683696_Sz1_K1_random0_M.npz $W/states/s4track/t128_B_4685286.npz $M/t128_B_4685286_M.npz $W/states/s4track/o128_B_4685752.npz $M/o128_B_4685752_M.npz
