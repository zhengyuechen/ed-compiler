# mirror subspaces at D = 3200 so that the D = 3200 gaps use the same kind of reference as D = 2400.  104 spins: the
# singlet after its long closing with its exact mirror image.  128 spins: the singlet and the
# K = 1 state A, each with its mirror image.
$MI 9 4 $M $ST/f104_S_4704588_e104_S_4684719_d104_S_4683694_c104_S_4683332_yc8_104_D2400_startA_s_4680329_Sz0_K0_seed0.npz
$RZ 9 4 $R/ritz104_S_D3200_converged.json mirror $ST/f104_S_4704588_e104_S_4684719_d104_S_4683694_c104_S_4683332_yc8_104_D2400_startA_s_4680329_Sz0_K0_seed0.npz $M/f104_S_4704588_e104_S_4684719_d104_S_4683694_c104_S_4683332_yc8_104_D2400_startA_s_4680329_Sz0_K0_seed0_M.npz
$MI 11 4 $M $ST/d128_S_4684825_n128_S_B_4683349_Sz0_K0_B0.npz $ST/d128_K1A_4684824_c128_K1_4684114_n128_K1_A_4683348_Sz1_K1_A0.npz
$RZ 11 4 $R/ritz128_S_D3200.json mirror $ST/d128_S_4684825_n128_S_B_4683349_Sz0_K0_B0.npz $M/d128_S_4684825_n128_S_B_4683349_Sz0_K0_B0_M.npz
$RZ 11 4 $R/ritz128_K1_D3200.json mirror $ST/d128_K1A_4684824_c128_K1_4684114_n128_K1_A_4683348_Sz1_K1_A0.npz $M/d128_K1A_4684824_c128_K1_4684114_n128_K1_A_4683348_Sz1_K1_A0_M.npz
