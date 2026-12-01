# as crossk_a for 104 spins (K = 0 singlet continued from start A, its mirror image; K = 2 state) and 80 spins
# (K = 0 singlet start B, mirror symmetric; K = 2 state and its mirror image).
$P $W/code/cross_k.py $V 9 4 $R/crossk104_s_k2.json $ST/c104_S_4683332_yc8_104_D2400_startA_s_4680329_Sz0_K0_seed0.npz $ST/s_k2_104_4704602_Sz0_K2_B0.npz $M/c104_S_4683332_yc8_104_D2400_startA_s_4680329_Sz0_K0_seed0_M.npz
$P $W/code/cross_k.py $V 9 4 $R/crossk104_sM_k2.json $M/c104_S_4683332_yc8_104_D2400_startA_s_4680329_Sz0_K0_seed0_M.npz $ST/s_k2_104_4704602_Sz0_K2_B0.npz diag=0
$P $W/code/cross_k.py $V 7 4 $R/crossk80_s_k2.json $ST/n80_S_B_4684717_Sz0_K0_B0.npz $ST/s_k2_80_4704602_Sz0_K2_B0.npz $M/s_k2_80_4704602_Sz0_K2_B0_M.npz
