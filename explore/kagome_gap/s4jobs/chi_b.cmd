# chirality of the K = 0 singlets at 104 spins (D = 2400 state and its image; the D = 3200 state after the long closing,
# which is close to an eigenstate of the end exchange), 80 spins (mirror symmetric state), 128 spins at D = 3200.
$P $W/code/cross_k.py $V 9 4 $R/chi104_S.json $ST/c104_S_4683332_yc8_104_D2400_startA_s_4680329_Sz0_K0_seed0.npz $M/c104_S_4683332_yc8_104_D2400_startA_s_4680329_Sz0_K0_seed0_M.npz what=chi
$P $W/code/cross_k.py $V 9 4 $R/chi104_S_D3200.json $ST/f104_S_4704588_e104_S_4684719_d104_S_4683694_c104_S_4683332_yc8_104_D2400_startA_s_4680329_Sz0_K0_seed0.npz what=chi
$P $W/code/cross_k.py $V 7 4 $R/chi80_S.json $ST/n80_S_B_4684717_Sz0_K0_B0.npz what=chi
$P $W/code/cross_k.py $V 11 4 $R/chi128_S_D3200.json $ST/d128_S_4684825_n128_S_B_4683349_Sz0_K0_B0.npz what=chi
