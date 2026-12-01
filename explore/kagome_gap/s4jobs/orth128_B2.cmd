# YC8 128 spins, S_z = 1, K = 1, D = 2400: continuation of the orthogonal search of a test run (still falling by 8e-5 per sweep
# after 30 sweeps, 12 of 41 solves above tolerance; its magnetisation was spreading from the left third over the whole
# cylinder).  Same constraints (orthogonal to A, A', N, N', weight 4), one more ladder, then up to 30 closing sweeps.
$P $V/explore/kagome_gap/s4_orth.py $V 11 4 2400 $O/o128_B2_$J.json $W/states/s4track/o128_B_4685752.npz $ST/c128_K1_4684114_n128_K1_A_4683348_Sz1_K1_A0.npz $ST/mirror/c128_K1_4684114_n128_K1_A_4683348_Sz1_K1_A0_M.npz $W/states/s4track/t128_B_4685286.npz $ST/mirror/t128_B_4685286_M.npz weight=4 maxit=40 ladders=1 close=30 show=7,12 save=$W/states/s4track name=o128_B2_$J
