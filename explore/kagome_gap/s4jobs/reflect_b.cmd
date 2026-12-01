# as reflect_a for 104 spins and 80 spins, D = 2400.
X=$W/states/s4/reflect; mkdir -p $X
$P $W/code/reflect_state.py $V 9 4 $X $M/s_k2_104_4704602_Sz0_K2_B0_M.npz $ST/s_k2_104_4704602_Sz0_K2_B0.npz $ST/c104_S_4683332_yc8_104_D2400_startA_s_4680329_Sz0_K0_seed0.npz
$P $W/code/cross_k.py $V 9 4 $R/crossk104_s_k2partner.json $ST/c104_S_4683332_yc8_104_D2400_startA_s_4680329_Sz0_K0_seed0.npz $X/s_k2_104_4704602_Sz0_K2_B0_M_P.npz $X/c104_S_4683332_yc8_104_D2400_startA_s_4680329_Sz0_K0_seed0_P.npz diag=0
$P $W/code/cross_k.py $V 9 4 $R/crossk104_sM_k2partner.json $M/c104_S_4683332_yc8_104_D2400_startA_s_4680329_Sz0_K0_seed0_M.npz $X/s_k2_104_4704602_Sz0_K2_B0_M_P.npz $X/c104_S_4683332_yc8_104_D2400_startA_s_4680329_Sz0_K0_seed0_P.npz diag=0
$P $W/code/cross_k.py $V 9 4 $R/crossk104_k2_checks.json $ST/s_k2_104_4704602_Sz0_K2_B0.npz $X/s_k2_104_4704602_Sz0_K2_B0_M_P.npz $X/s_k2_104_4704602_Sz0_K2_B0_P.npz diag=0
$P $W/code/reflect_state.py $V 7 4 $X $M/s_k2_80_4704602_Sz0_K2_B0_M.npz $ST/s_k2_80_4704602_Sz0_K2_B0.npz $ST/n80_S_B_4684717_Sz0_K0_B0.npz
$P $W/code/cross_k.py $V 7 4 $R/crossk80_s_k2partner.json $ST/n80_S_B_4684717_Sz0_K0_B0.npz $X/s_k2_80_4704602_Sz0_K2_B0_M_P.npz $X/n80_S_B_4684717_Sz0_K0_B0_P.npz diag=0
$P $W/code/cross_k.py $V 7 4 $R/crossk80_k2_checks.json $ST/s_k2_80_4704602_Sz0_K2_B0.npz $X/s_k2_80_4704602_Sz0_K2_B0_M_P.npz $X/s_k2_80_4704602_Sz0_K2_B0_P.npz diag=0
