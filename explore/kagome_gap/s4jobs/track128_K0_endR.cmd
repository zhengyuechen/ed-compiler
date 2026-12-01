# the K = 0 branch 104 -> 128 spins.  The continued 104-spin K = 0 state A0 with two rings added at one end (endR),
# continued freely at D = 2400; overlaps with the stored 128-spin K = 0 states C, A, B.
$P $V/explore/kagome_gap/s4_orth.py $V 11 4 2400 $O/t128_K0_endR_$J.json $W/states/s4len2/len128_c104_K0A0_endR.npz $ST/n128_K0_C_4683697_Sz1_K0_C0.npz $ST/n128_K0_A_4683697_Sz1_K0_A0.npz $ST/n128_K0_B_4683697_Sz1_K0_B0.npz weight=0 maxit=40 ladders=2 close=20 show=15,20 save=$W/states/s4track name=t128_K0_endR_$J
