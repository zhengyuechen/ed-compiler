# YC8 128 spins, S_z = 1, K = 1, D = 2400: the end-lengthened B (endR) of a test run continued (after 30 sweeps it was still moving:
# magnetisation flowing to the left, overlap with the one-sided state N rising).  Free continuation as before (s4_orth.py,
# weight 0), one more ladder, then up to 30 closing sweeps, until energy and profile stop together.
$P $V/explore/kagome_gap/s4_orth.py $V 11 4 2400 $O/t128_BendR2_$J.json $W/states/s4track/t128_BendR_4689401.npz $ST/c128_K1_4684114_n128_K1_A_4683348_Sz1_K1_A0.npz $ST/mirror/c128_K1_4684114_n128_K1_A_4683348_Sz1_K1_A0_M.npz $W/states/s4track/t128_B_4685286.npz $ST/mirror/t128_B_4685286_M.npz $ST/n128_K1_C_4683696_Sz1_K1_C0.npz weight=0 maxit=40 ladders=1 close=30 show=15,20 save=$W/states/s4track name=t128_BendR2_$J
