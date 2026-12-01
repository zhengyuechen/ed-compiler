# step 1b, 128 spins: the response of the stored K = 1 triplets (A, N, C, F) and the K = 0 triplet C with the K = 2
# singlet pair as kets (operator momentum K_triplet - 2).
X=$W/states/s4track; Y=$W/states/s4phys; S2=$ST/s_k2_128_4704602_Sz0_K2_B0.npz; F2=$W/states/s4/reflect/s_k2_128_4704602_Sz0_K2_B0_M_P.npz; C="$P $W/code/cross_k.py $V 11 4"
$C $R/resp128_K1_A_k2.json $ST/c128_K1_4684114_n128_K1_A_4683348_Sz1_K1_A0.npz $S2 $F2 what=spin
$C $R/resp128_K1_N_k2.json $X/t128_B_4685286.npz $S2 $F2 what=spin
$C $R/resp128_K1_C_k2.json $ST/n128_K1_C_4683696_Sz1_K1_C0.npz $S2 $F2 what=spin
$C $R/resp128_K1_F_k2.json $Y/p128_Ffree_4704578.npz $S2 $F2 what=spin
$C $R/norm128_K3_k2.json $S2 $F2 what=norm kop=3
$C $R/resp128_K0_C_k2.json $ST/n128_K0_C_4683697_Sz1_K0_C0.npz $S2 $F2 what=spin
