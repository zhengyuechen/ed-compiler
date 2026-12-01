# YC8 104 spins, D = 2400, S_z = 1, K = 2: the three states of a test run (starts random/D=1200, A, B) and
# the mirror image of the lowest (start B): overlaps and the lowest level of their span, for the comparison with the K = 1
# and K = 0 mirror subspaces.
$MI 9 4 $M $ST/k2_104_B_4685426_Sz1_K2_B0.npz
$RZ 9 4 $R/ritz104_K2.json mirror $ST/k2_104_B_4685426_Sz1_K2_B0.npz $M/k2_104_B_4685426_Sz1_K2_B0_M.npz $ST/k2_104_A_4685425_Sz1_K2_A0.npz $ST/k2_104_4685289_yc8_104_D1200_4680329_Sz1_K2_seed0.npz
