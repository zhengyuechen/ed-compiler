# chirality at 128 spins, D = 2400, of the K = 2 state, the random-start K = 0 singlet (and its element with the start-B
# singlet), the one-sided K = 1 triplet A and the two-sided K = 0 triplet C.
$P $W/code/cross_k.py $V 11 4 $R/chi128_K2S.json $ST/s_k2_128_4704602_Sz0_K2_B0.npz what=chi
$P $W/code/cross_k.py $V 11 4 $R/chi128_Srandom.json $ST/n128_S_random_4683349_Sz0_K0_random0.npz $ST/n128_S_B_4683349_Sz0_K0_B0.npz what=chi
$P $W/code/cross_k.py $V 11 4 $R/chi128_K1A.json $ST/c128_K1_4684114_n128_K1_A_4683348_Sz1_K1_A0.npz what=chi
$P $W/code/cross_k.py $V 11 4 $R/chi128_K0C.json $ST/n128_K0_C_4683697_Sz1_K0_C0.npz what=chi
