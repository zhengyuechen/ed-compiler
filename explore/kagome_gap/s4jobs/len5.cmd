# start file for the K = 2 singlet at 152 spins: the 128-spin K = 2 state with two rings inserted in the middle
#.
mkdir -p $W/states/s4len2
$P $W/code/lengthen.py $V $ST/s_k2_128_4704602_Sz0_K2_B0.npz 11 4 $W/states/s4len2/len152_s_k2_128_mid.npz > $R/len152_s_k2_128_mid.json
