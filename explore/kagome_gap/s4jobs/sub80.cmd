# YC8 80 spins, D = 2400: mirror images and subspaces, so that the K = 0 / K = 1 order and the singlet
# reference are taken the same way as at 104 and 128 spins (settle the order after the remaining starts and
# the K = 1 mirror combination).  Singlet {B, B'}; K = 0 {A, A'}; K = 1 {B, B', A, A', C, C'}, then with the random start.
$MI 7 4 $M $ST/n80_S_B_4684717_Sz0_K0_B0.npz $ST/n80_K0_A_4684718_Sz1_K0_A0.npz $ST/n80_K1_B_4684717_Sz1_K1_B0.npz $ST/n80_K1_A_4684717_Sz1_K1_A0.npz $ST/n80_K1_C_4684718_Sz1_K1_C0.npz
$RZ 7 4 $R/ritz80_S.json mirror $ST/n80_S_B_4684717_Sz0_K0_B0.npz $M/n80_S_B_4684717_Sz0_K0_B0_M.npz
$RZ 7 4 $R/ritz80_K0.json mirror $ST/n80_K0_A_4684718_Sz1_K0_A0.npz $M/n80_K0_A_4684718_Sz1_K0_A0_M.npz
$RZ 7 4 $R/ritz80_K1.json mirror $ST/n80_K1_B_4684717_Sz1_K1_B0.npz $M/n80_K1_B_4684717_Sz1_K1_B0_M.npz $ST/n80_K1_A_4684717_Sz1_K1_A0.npz $M/n80_K1_A_4684717_Sz1_K1_A0_M.npz $ST/n80_K1_C_4684718_Sz1_K1_C0.npz $M/n80_K1_C_4684718_Sz1_K1_C0_M.npz
$MI 7 4 $M $ST/n80_K1_random_4684717_Sz1_K1_random0.npz
$RZ 7 4 $R/ritz80_K1_8.json mirror prior=$R/ritz80_K1.json $ST/n80_K1_B_4684717_Sz1_K1_B0.npz $M/n80_K1_B_4684717_Sz1_K1_B0_M.npz $ST/n80_K1_A_4684717_Sz1_K1_A0.npz $M/n80_K1_A_4684717_Sz1_K1_A0_M.npz $ST/n80_K1_C_4684718_Sz1_K1_C0.npz $M/n80_K1_C_4684718_Sz1_K1_C0_M.npz $ST/n80_K1_random_4684717_Sz1_K1_random0.npz $M/n80_K1_random_4684717_Sz1_K1_random0_M.npz
