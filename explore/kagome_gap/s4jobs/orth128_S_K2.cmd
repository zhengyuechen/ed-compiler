# how many low singlets?  128 spins, S_z = 0, K = 2, D = 2400: the next state orthogonal to the stored K = 2
# state (weight 4), from the random-start K = 2 state of a test run.  The K = 0 pair has two members; if the pattern picture
# with four members holds, a second K = 2 state should lie within about 1e-3.
$P $V/explore/kagome_gap/s4_orth.py $V 11 4 2400 $O/o128_S_K2_$J.json $ST/s_k2_128_random_4705884_Sz0_K2_random0.npz $ST/s_k2_128_4704602_Sz0_K2_B0.npz weight=4 maxit=24 ladders=2 close=12 save=$W/states/s4track name=o128_S_K2_$J
