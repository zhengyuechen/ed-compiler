# YC8 128 spins, S_z = 1, K = 1, D = 2400 (option A): the whole 104-spin B at D = 2400 with two rings
# added at one end (endR; lengthen.py cut=17 / cut=0, CPU a test run / 4689041: no bond of the source is cut, the four new
# layers start with bond dimension 1), continued freely in the original Hamiltonian (s4_orth.py, weight 0); the overlaps
# with the known 128-spin states A, A', N, N', C are watched; layer S_z and the rows at the new end after every sweep.
$P $V/explore/kagome_gap/s4_orth.py $V 11 4 2400 $O/t128_BendR_$J.json $W/states/s4len/len128_c104_K1B_endR.npz $ST/c128_K1_4684114_n128_K1_A_4683348_Sz1_K1_A0.npz $ST/mirror/c128_K1_4684114_n128_K1_A_4683348_Sz1_K1_A0_M.npz $W/states/s4track/t128_B_4685286.npz $ST/mirror/t128_B_4685286_M.npz $ST/n128_K1_C_4683696_Sz1_K1_C0.npz weight=0 maxit=40 ladders=2 close=12 show=15,20 save=$W/states/s4track name=t128_BendR_$J
