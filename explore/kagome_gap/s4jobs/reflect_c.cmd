# 152 spins (K = 2 state of a test run) and 56 spins (a test run; K = 0 singlet of 2026-11-23), D = 2400: mirror image
# of the K = 2 state, its level with the image, the partner phi2 = P(image), and the matrix elements of D_pi from the K = 0
# singlet and its mirror image to psi2 and phi2.
X=$W/states/s4/reflect; mkdir -p $X
$MI 13 4 $M $ST/s_k2_152_4705883_Sz0_K2_B0.npz
$RZ 13 4 $R/ritz152_S_K2.json mirror $ST/s_k2_152_4705883_Sz0_K2_B0.npz $M/s_k2_152_4705883_Sz0_K2_B0_M.npz
$P $W/code/reflect_state.py $V 13 4 $X $M/s_k2_152_4705883_Sz0_K2_B0_M.npz $ST/s_k2_152_4705883_Sz0_K2_B0.npz $ST/n152_S_B_4704594_Sz0_K0_B0.npz
$P $W/code/cross_k.py $V 13 4 $R/crossk152_s_k2.json $ST/n152_S_B_4704594_Sz0_K0_B0.npz $ST/s_k2_152_4705883_Sz0_K2_B0.npz $M/n152_S_B_4704594_Sz0_K0_B0_M.npz
$P $W/code/cross_k.py $V 13 4 $R/crossk152_sM_k2.json $M/n152_S_B_4704594_Sz0_K0_B0_M.npz $ST/s_k2_152_4705883_Sz0_K2_B0.npz diag=0
$P $W/code/cross_k.py $V 13 4 $R/crossk152_s_k2partner.json $ST/n152_S_B_4704594_Sz0_K0_B0.npz $X/s_k2_152_4705883_Sz0_K2_B0_M_P.npz $X/n152_S_B_4704594_Sz0_K0_B0_P.npz diag=0
$P $W/code/cross_k.py $V 13 4 $R/crossk152_sM_k2partner.json $M/n152_S_B_4704594_Sz0_K0_B0_M.npz $X/s_k2_152_4705883_Sz0_K2_B0_M_P.npz $X/n152_S_B_4704594_Sz0_K0_B0_P.npz diag=0
$P $W/code/cross_k.py $V 13 4 $R/crossk152_k2_checks.json $ST/s_k2_152_4705883_Sz0_K2_B0.npz $X/s_k2_152_4705883_Sz0_K2_B0_M_P.npz $X/s_k2_152_4705883_Sz0_K2_B0_P.npz diag=0
$MI 5 4 $M $ST/s_k2_56_4705884_Sz0_K2_B0.npz $SRC/yc8_56_D2400_4680329_Sz0_K0_seed0.npz
$RZ 5 4 $R/ritz56_S_K2.json mirror $ST/s_k2_56_4705884_Sz0_K2_B0.npz $M/s_k2_56_4705884_Sz0_K2_B0_M.npz
$P $W/code/reflect_state.py $V 5 4 $X $M/s_k2_56_4705884_Sz0_K2_B0_M.npz $ST/s_k2_56_4705884_Sz0_K2_B0.npz
$P $W/code/cross_k.py $V 5 4 $R/crossk56_s_k2.json $SRC/yc8_56_D2400_4680329_Sz0_K0_seed0.npz $ST/s_k2_56_4705884_Sz0_K2_B0.npz $M/yc8_56_D2400_4680329_Sz0_K0_seed0_M.npz
$P $W/code/cross_k.py $V 5 4 $R/crossk56_s_k2partner.json $SRC/yc8_56_D2400_4680329_Sz0_K0_seed0.npz $X/s_k2_56_4705884_Sz0_K2_B0_M_P.npz diag=0
$P $W/code/cross_k.py $V 5 4 $R/crossk56_k2_checks.json $ST/s_k2_56_4705884_Sz0_K2_B0.npz $X/s_k2_56_4705884_Sz0_K2_B0_M_P.npz $X/s_k2_56_4705884_Sz0_K2_B0_P.npz diag=0
