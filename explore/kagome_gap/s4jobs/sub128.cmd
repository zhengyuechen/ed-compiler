# YC8 128 spins, D = 2400: mirror images and subspaces.  Singlet: is the DMRG singlet again one of two end-exchange partners
# (span {B, B'})?  K = 1: the continued pattern-A state, its image and the centre state C.
$MI 11 4 $M $ST/n128_S_B_4683349_Sz0_K0_B0.npz $ST/c128_K1_4684114_n128_K1_A_4683348_Sz1_K1_A0.npz
$RZ 11 4 $R/ritz128_S.json mirror $ST/n128_S_B_4683349_Sz0_K0_B0.npz $M/n128_S_B_4683349_Sz0_K0_B0_M.npz
$RZ 11 4 $R/ritz128_K1.json mirror $ST/c128_K1_4684114_n128_K1_A_4683348_Sz1_K1_A0.npz $M/c128_K1_4684114_n128_K1_A_4683348_Sz1_K1_A0_M.npz $ST/n128_K1_C_4683696_Sz1_K1_C0.npz
