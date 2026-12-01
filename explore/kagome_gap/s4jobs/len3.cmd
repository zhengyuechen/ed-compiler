# start files 128 -> 152 spins for the two-sided states (two rings inserted in the middle, the ends untouched),
# with the lengthen.py (read only).  Sources at D = 2400: K = 0 state C, K = 1 state C.
mkdir -p $W/states/s4len2
$P $W/code/lengthen.py $V $ST/n128_K0_C_4683697_Sz1_K0_C0.npz 11 4 $W/states/s4len2/len152_n128_K0C_mid.npz > $R/len152_n128_K0C_mid.json
$P $W/code/lengthen.py $V $ST/n128_K1_C_4683696_Sz1_K1_C0.npz 11 4 $W/states/s4len2/len152_n128_K1C_mid.npz > $R/len152_n128_K1C_mid.json
