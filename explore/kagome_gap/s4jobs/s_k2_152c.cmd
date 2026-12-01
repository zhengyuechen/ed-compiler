# 152 spins, S_z = 0, K = 2, D = 2400: the lengthened 128-spin K = 2 state continued freely (weight 0); the overlap with
# the state of a test run (0.0519 above the K = 0 singlet) is only watched.
$P $V/explore/kagome_gap/s4_orth.py $V 13 4 2400 $O/s_k2_152_len_$J.json $W/states/s4len2/len152_s_k2_128_mid.npz $ST/s_k2_152_4705883_Sz0_K2_B0.npz weight=0 maxit=40 ladders=2 close=12 show=9,14 save=$W/states/s4track name=s_k2_152_len_$J
