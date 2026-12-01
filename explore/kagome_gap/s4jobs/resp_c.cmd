# part 1 (reuse of stored wave functions): the layer-resolved spin response of the remaining members of the 128-spin
# K = 1 eleven-state set (the set with stored overlap and Hamiltonian matrices, ritz128_K1_11.json), from the K = 0 singlet
# and its mirror image, and from the K = 2 pair; and of the six-state K = 0 set (ritz128_K0.json).
X=$W/states/s4track; S0=$ST/n128_S_B_4683349_Sz0_K0_B0.npz; SM=$M/n128_S_B_4683349_Sz0_K0_B0_M.npz; S2=$ST/s_k2_128_4704602_Sz0_K2_B0.npz; F2=$W/states/s4/reflect/s_k2_128_4704602_Sz0_K2_B0_M_P.npz; C="$P $W/code/cross_k.py $V 11 4"
$C $R/resp128_K1_NM.json $M/t128_B_4685286_M.npz $S0 $SM what=spin
$C $R/resp128_K1_R.json $ST/c128_K1_4684114_n128_K1_random_4683696_Sz1_K1_random0.npz $S0 $SM what=spin
$C $R/resp128_K1_RM.json $M/c128_K1_4684114_n128_K1_random_4683696_Sz1_K1_random0_M.npz $S0 $SM what=spin
$C $R/resp128_K1_T.json $X/o128_B_4685752.npz $S0 $SM what=spin
$C $R/resp128_K1_TM.json $M/o128_B_4685752_M.npz $S0 $SM what=spin
$C $R/resp128_K1_Fc.json $X/o128_B2_4690313.npz $S0 $SM what=spin
$C $R/resp128_K1_FcM.json $M/o128_B2_4690313_M.npz $S0 $SM what=spin
$C $R/resp128_K1_AM_k2.json $M/c128_K1_4684114_n128_K1_A_4683348_Sz1_K1_A0_M.npz $S2 $F2 what=spin
$C $R/resp128_K1_NM_k2.json $M/t128_B_4685286_M.npz $S2 $F2 what=spin
$C $R/resp128_K1_R_k2.json $ST/c128_K1_4684114_n128_K1_random_4683696_Sz1_K1_random0.npz $S2 $F2 what=spin
$C $R/resp128_K1_RM_k2.json $M/c128_K1_4684114_n128_K1_random_4683696_Sz1_K1_random0_M.npz $S2 $F2 what=spin
$C $R/resp128_K1_T_k2.json $X/o128_B_4685752.npz $S2 $F2 what=spin
$C $R/resp128_K1_TM_k2.json $M/o128_B_4685752_M.npz $S2 $F2 what=spin
$C $R/resp128_K1_Fc_k2.json $X/o128_B2_4690313.npz $S2 $F2 what=spin
$C $R/resp128_K1_FcM_k2.json $M/o128_B2_4690313_M.npz $S2 $F2 what=spin
$C $R/resp128_K0_CM.json $M/n128_K0_C_4683697_Sz1_K0_C0_M.npz $S0 $SM what=spin
$C $R/resp128_K0_EL.json $X/t128_K0_endL_4704599.npz $S0 $SM what=spin
$C $R/resp128_K0_ELM.json $M/t128_K0_endL_4704599_M.npz $S0 $SM what=spin
$C $R/resp128_K0_AM.json $M/n128_K0_A_4683697_Sz1_K0_A0_M.npz $S0 $SM what=spin
