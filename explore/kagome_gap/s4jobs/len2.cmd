# start files for (A) the method control 80 -> 104 spins and (B) the K = 0 branch 104 -> 128 spins, with the physics
# line's lengthen.py (read only).  80-spin sources: the lowest K = 1 state (start B, a test run) and the K = 0 state (start A,
# a test run) at D = 2400; 104-spin source: the continued K = 0 state A0.  cut=0 / cut=n: rings added at the left / right end.
mkdir -p $W/states/s4len2
$P $W/code/lengthen.py $V $ST/n80_K1_B_4684717_Sz1_K1_B0.npz 7 4 $W/states/s4len2/len104_n80_K1B_endR.npz cut=13 > $R/len104_n80_K1B_endR.json
$P $W/code/lengthen.py $V $ST/n80_K1_B_4684717_Sz1_K1_B0.npz 7 4 $W/states/s4len2/len104_n80_K1B_endL.npz cut=0 > $R/len104_n80_K1B_endL.json
$P $W/code/lengthen.py $V $ST/n80_K1_B_4684717_Sz1_K1_B0.npz 7 4 $W/states/s4len2/len104_n80_K1B_mid.npz > $R/len104_n80_K1B_mid.json
$P $W/code/lengthen.py $V $ST/n80_K0_A_4684718_Sz1_K0_A0.npz 7 4 $W/states/s4len2/len104_n80_K0A_endR.npz cut=13 > $R/len104_n80_K0A_endR.json
$P $W/code/lengthen.py $V $ST/n80_K0_A_4684718_Sz1_K0_A0.npz 7 4 $W/states/s4len2/len104_n80_K0A_mid.npz > $R/len104_n80_K0A_mid.json
$P $W/code/lengthen.py $V $ST/c104_K0_4683333_yc8_104_D2400_startA_t0_4681924_Sz1_K0_seed0.npz 9 4 $W/states/s4len2/len128_c104_K0A0_endR.npz cut=17 > $R/len128_c104_K0A0_endR.json
$P $W/code/lengthen.py $V $ST/c104_K0_4683333_yc8_104_D2400_startA_t0_4681924_Sz1_K0_seed0.npz 9 4 $W/states/s4len2/len128_c104_K0A0_endL.npz cut=0 > $R/len128_c104_K0A0_endL.json
