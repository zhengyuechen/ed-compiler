# the missing members of the stored sets at 104 and 152 spins.  104: mirror image of A against the K = 2 pair,
# mirror image of the K = 0 state A0; 152: mirror images of the lowest one-sided state and of the N-type state.
S0=$ST/c104_S_4683332_yc8_104_D2400_startA_s_4680329_Sz0_K0_seed0.npz; SM=$M/c104_S_4683332_yc8_104_D2400_startA_s_4680329_Sz0_K0_seed0_M.npz; S2=$ST/s_k2_104_4704602_Sz0_K2_B0.npz; F2=$W/states/s4/reflect/s_k2_104_4704602_Sz0_K2_B0_M_P.npz; C="$P $W/code/cross_k.py $V 9 4"
$C $R/resp104_K1_AM_k2.json $M/c104_K1A_4683331_yc8_104_D2400_startA_t_4680329_Sz1_K1_seed0_M.npz $S2 $F2 what=spin
$C $R/resp104_K0_AM.json $M/c104_K0_4683333_yc8_104_D2400_startA_t0_4681924_Sz1_K0_seed0_M.npz $S0 $SM what=spin
S0=$ST/n152_S_B_4704594_Sz0_K0_B0.npz; SM=$M/n152_S_B_4704594_Sz0_K0_B0_M.npz; C="$P $W/code/cross_k.py $V 13 4"
$C $R/resp152_K1_lowM.json $M/n152_K1_C_4704592_Sz1_K1_C0_M.npz $S0 $SM what=spin
$C $R/resp152_K1_NM.json $M/n152_K1_A_4704591_Sz1_K1_A0_M.npz $S0 $SM what=spin
$C $R/norm152_K0.json $S0 $SM what=norm kop=0
