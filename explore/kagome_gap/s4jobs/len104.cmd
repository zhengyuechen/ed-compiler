# the 104-spin K = 1 candidates at D = 2400 written on 128 spins (lengthen.py: cut at bond 8, two rings put in as singlets).
mkdir -p $W/states/s4len
$P $W/code/lengthen.py $V $ST/c104_K1B_4683331_yc8_104_D2400_startB_t_4680329_Sz1_K1_seed0.npz 9 4 $W/states/s4len/len128_c104_K1B_cut8.npz > $R/len128_c104_K1B_cut8.json
$P $W/code/lengthen.py $V $ST/c104_K1A_4683331_yc8_104_D2400_startA_t_4680329_Sz1_K1_seed0.npz 9 4 $W/states/s4len/len128_c104_K1A_cut8.npz > $R/len128_c104_K1A_cut8.json
$P $W/code/lengthen.py $V $M/c104_K1B_4683331_yc8_104_D2400_startB_t_4680329_Sz1_K1_seed0_M.npz 9 4 $W/states/s4len/len128_c104_K1Bm_cut8.npz > $R/len128_c104_K1Bm_cut8.json
