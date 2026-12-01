# 152 spins, S_z = 1, K = 0, D = 2400: the two fresh starts only reached a one-sided state 0.157 above the
# singlet.  The 128-spin two-sided K = 0 state C with two rings inserted in the middle, continued freely (weight 0); the
# overlap with the stored one-sided 152-spin K = 0 state is only watched.
$P $V/explore/kagome_gap/s4_orth.py $V 13 4 2400 $O/t152_K0C_$J.json $W/states/s4len2/len152_n128_K0C_mid.npz $ST/n152_K0_C_4704596_Sz1_K0_C0.npz weight=0 maxit=40 ladders=2 close=12 show=9,14 save=$W/states/s4track name=t152_K0C_$J
