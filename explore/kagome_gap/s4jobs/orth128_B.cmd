# YC8 128 spins, S_z = 1, K = 1, D = 2400: search for a further branch.  From the lengthened 104-spin B (the same start as job
# 4685286), orthogonal to the two one-sided classes found so far and their exact mirror images: A, A', N, N'
# (penalty weight 4, stored states in host memory), ladder twice + closings, layer S_z and rows after every sweep; the
# overlaps with C are not constrained (C is higher).  One H100.
$P $V/explore/kagome_gap/s4_orth.py $V 11 4 2400 $O/o128_B_$J.json $W/states/s4len/len128_c104_K1B_cut8.npz $ST/c128_K1_4684114_n128_K1_A_4683348_Sz1_K1_A0.npz $ST/mirror/c128_K1_4684114_n128_K1_A_4683348_Sz1_K1_A0_M.npz $W/states/s4track/t128_B_4685286.npz $ST/mirror/t128_B_4685286_M.npz weight=4 maxit=40 ladders=2 close=12 show=7,12 save=$W/states/s4track name=o128_B_$J
