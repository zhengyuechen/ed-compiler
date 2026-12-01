# 128 spins, S_z = 0, K = 2, D = 2400: the next INDEPENDENT level, orthogonal to the whole symmetry pair (psi2 and its
# partner phi2 = P of its end-exchanged image, weight 4 each), from the random-start K = 2 state of a test run.
$P $V/explore/kagome_gap/s4_orth.py $V 11 4 2400 $O/o128_S_K2d_$J.json $ST/s_k2_128_random_4705884_Sz0_K2_random0.npz $ST/s_k2_128_4704602_Sz0_K2_B0.npz $W/states/s4/reflect/s_k2_128_4704602_Sz0_K2_B0_M_P.npz weight=4 maxit=24 ladders=2 close=12 save=$W/states/s4track name=o128_S_K2d_$J
