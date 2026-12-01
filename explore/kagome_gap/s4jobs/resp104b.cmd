# step 1b, 104 spins: the same response with the K = 2 singlet pair as kets (psi2 and its partner phi2 = P of the
# end-exchanged image); the operator then carries momentum K_triplet - 2.  At 104 spins the spread state B has 15-30 times
# less weight from the K = 0 singlets than the one-sided A: which singlet is B built on?
S2=$ST/s_k2_104_4704602_Sz0_K2_B0.npz; F2=$W/states/s4/reflect/s_k2_104_4704602_Sz0_K2_B0_M_P.npz; C="$P $W/code/cross_k.py $V 9 4"
$C $R/resp104_K1_B_k2.json $ST/c104_K1B_4683331_yc8_104_D2400_startB_t_4680329_Sz1_K1_seed0.npz $S2 $F2 what=spin
$C $R/resp104_K1_BM_k2.json $M/c104_K1B_4683331_yc8_104_D2400_startB_t_4680329_Sz1_K1_seed0_M.npz $S2 $F2 what=spin
$C $R/resp104_K1_A_k2.json $ST/c104_K1A_4683331_yc8_104_D2400_startA_t_4680329_Sz1_K1_seed0.npz $S2 $F2 what=spin
$C $R/norm104_K3_k2.json $S2 $F2 what=norm kop=3
$C $R/resp104_K0_A_k2.json $ST/c104_K0_4683333_yc8_104_D2400_startA_t0_4681924_Sz1_K0_seed0.npz $S2 $F2 what=spin
$C $R/resp104_K2_B_k2.json $ST/k2_104_B_4685426_Sz1_K2_B0.npz $S2 $F2 what=spin
