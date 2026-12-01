# YC8 128 spins, S_z = 1, K = 1, D = 2400: the 104-spin candidate Bm lengthened by two rings (lengthen.py, cut at bond 8, CPU job
# 4685206) continued freely in the original Hamiltonian (s4_orth.py with weight 0: no penalty; the overlaps with the known
# 128-spin states A, its exact mirror image and C are only watched), ladder twice + closings; layer S_z and row energies after
# every sweep (rows at layers 7-12 = the neighbourhood of the inserted layers 8-11).  One state per process.
$P $V/explore/kagome_gap/s4_orth.py $V 11 4 2400 $O/t128_Bm_$J.json $W/states/s4len/len128_c104_K1Bm_cut8.npz $ST/c128_K1_4684114_n128_K1_A_4683348_Sz1_K1_A0.npz $ST/mirror/c128_K1_4684114_n128_K1_A_4683348_Sz1_K1_A0_M.npz $ST/n128_K1_C_4683696_Sz1_K1_C0.npz weight=0 maxit=40 ladders=2 close=12 show=7,12 save=$W/states/s4track name=t128_Bm_$J
