# step 1, 104 spins, D = 2400: can a spin flip in the middle see the known spread state B?  K = 1: B, its mirror image,
# A, its mirror image; K = 0: A0, B0, the two-sided state of the control; K = 2.  Kets: the K = 0 singlet and its mirror image.
S0=$ST/c104_S_4683332_yc8_104_D2400_startA_s_4680329_Sz0_K0_seed0.npz; SM=$M/c104_S_4683332_yc8_104_D2400_startA_s_4680329_Sz0_K0_seed0_M.npz; C="$P $W/code/cross_k.py $V 9 4"
$C $R/norm104_K1.json $S0 $SM what=norm kop=1
$C $R/resp104_K1_B.json $ST/c104_K1B_4683331_yc8_104_D2400_startB_t_4680329_Sz1_K1_seed0.npz $S0 $SM what=spin
$C $R/resp104_K1_BM.json $M/c104_K1B_4683331_yc8_104_D2400_startB_t_4680329_Sz1_K1_seed0_M.npz $S0 $SM what=spin
$C $R/resp104_K1_A.json $ST/c104_K1A_4683331_yc8_104_D2400_startA_t_4680329_Sz1_K1_seed0.npz $S0 $SM what=spin
$C $R/resp104_K1_AM.json $M/c104_K1A_4683331_yc8_104_D2400_startA_t_4680329_Sz1_K1_seed0_M.npz $S0 $SM what=spin
$C $R/norm104_K0.json $S0 $SM what=norm kop=0
$C $R/resp104_K0_A.json $ST/c104_K0_4683333_yc8_104_D2400_startA_t0_4681924_Sz1_K0_seed0.npz $S0 $SM what=spin
$C $R/resp104_K0_B.json $ST/c104_K0_4683333_yc8_104_D2400_startB_t0_4681924_Sz1_K0_seed0.npz $S0 $SM what=spin
$C $R/resp104_K0_mid.json $W/states/s4track/ctl104_K0_mid_4704587.npz $S0 $SM what=spin
$C $R/norm104_K2.json $S0 $SM what=norm kop=2
$C $R/resp104_K2_B.json $ST/k2_104_B_4685426_Sz1_K2_B0.npz $S0 $SM what=spin
