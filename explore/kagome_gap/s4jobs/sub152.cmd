# 152 spins, D = 2400: mirror subspaces.  Singlet (start B) with its mirror image; K = 1: the lowest one-sided state
# (start C, a test run) and the second type (start A, a test run), each with its mirror image.
$MI 13 4 $M $ST/n152_S_B_4704594_Sz0_K0_B0.npz $ST/n152_K1_C_4704592_Sz1_K1_C0.npz $ST/n152_K1_A_4704591_Sz1_K1_A0.npz
$RZ 13 4 $R/ritz152_S.json mirror $ST/n152_S_B_4704594_Sz0_K0_B0.npz $M/n152_S_B_4704594_Sz0_K0_B0_M.npz
$RZ 13 4 $R/ritz152_K1.json mirror $ST/n152_K1_C_4704592_Sz1_K1_C0.npz $M/n152_K1_C_4704592_Sz1_K1_C0_M.npz $ST/n152_K1_A_4704591_Sz1_K1_A0.npz $M/n152_K1_A_4704591_Sz1_K1_A0_M.npz
