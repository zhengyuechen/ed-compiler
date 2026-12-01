# the S_z = 0, K = 2 states with their exact mirror images (the K = 0 singlets were lowered by 3e-4 this way
# at 104 and 128 spins), D = 2400.
$MI 11 4 $M $ST/s_k2_128_4704602_Sz0_K2_B0.npz
$RZ 11 4 $R/ritz128_S_K2.json mirror $ST/s_k2_128_4704602_Sz0_K2_B0.npz $M/s_k2_128_4704602_Sz0_K2_B0_M.npz
$MI 9 4 $M $ST/s_k2_104_4704602_Sz0_K2_B0.npz
$RZ 9 4 $R/ritz104_S_K2.json mirror $ST/s_k2_104_4704602_Sz0_K2_B0.npz $M/s_k2_104_4704602_Sz0_K2_B0_M.npz
$MI 7 4 $M $ST/s_k2_80_4704602_Sz0_K2_B0.npz
$RZ 7 4 $R/ritz80_S_K2.json mirror $ST/s_k2_80_4704602_Sz0_K2_B0.npz $M/s_k2_80_4704602_Sz0_K2_B0_M.npz
