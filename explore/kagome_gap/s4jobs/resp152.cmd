# step 1, 152 spins (K = 1: the lowest one-sided state, the N-type state, the start-B state) and 80 spins (K = 1 start
# B, K = 0 start A; the singlet there is mirror symmetric) and 56 spins (K = 1), D = 2400.
S0=$ST/n152_S_B_4704594_Sz0_K0_B0.npz; SM=$M/n152_S_B_4704594_Sz0_K0_B0_M.npz; C="$P $W/code/cross_k.py $V 13 4"
$C $R/norm152_K1.json $S0 $SM what=norm kop=1
$C $R/resp152_K1_low.json $ST/n152_K1_C_4704592_Sz1_K1_C0.npz $S0 $SM what=spin
$C $R/resp152_K1_N.json $ST/n152_K1_A_4704591_Sz1_K1_A0.npz $S0 $SM what=spin
$C $R/resp152_K1_B.json $ST/n152_K1_B_4704590_Sz1_K1_B0.npz $S0 $SM what=spin
S0=$ST/n80_S_B_4684717_Sz0_K0_B0.npz; C="$P $W/code/cross_k.py $V 7 4"
$C $R/norm80_K1.json $S0 what=norm kop=1
$C $R/resp80_K1_B.json $ST/n80_K1_B_4684717_Sz1_K1_B0.npz $S0 what=spin
$C $R/resp80_K1_A.json $ST/n80_K1_A_4684717_Sz1_K1_A0.npz $S0 what=spin
$C $R/norm80_K0.json $S0 what=norm kop=0
$C $R/resp80_K0_A.json $ST/n80_K0_A_4684718_Sz1_K0_A0.npz $S0 what=spin
S0=$SRC/yc8_56_D2400_4680329_Sz0_K0_seed0.npz; C="$P $W/code/cross_k.py $V 5 4"
$C $R/norm56_K1.json $S0 what=norm kop=1
$C $R/resp56_K1.json $SRC/yc8_56_D2400_startB_t_4680329_Sz1_K1_seed0.npz $S0 what=spin
