# question 2: is the two-sided plateau of the left-end-lengthened run (a test run, sweeps 1-17, gap about 0.1424) the
# state F?  The same start again, one ladder + one closing sweep, the state saved on the plateau; overlaps with F, F', C, N, A
# after every sweep.  One H100.
$P $V/explore/kagome_gap/s4_orth.py $V 11 4 2400 $O/p128_endLplateau_$J.json $W/states/s4len/len128_c104_K1B_endL.npz $W/states/s4track/o128_B2_4690313.npz $W/states/s4phys/o128_B2_4690313_M.npz $ST/n128_K1_C_4683696_Sz1_K1_C0.npz $W/states/s4track/t128_B_4685286.npz $ST/c128_K1_4684114_n128_K1_A_4683348_Sz1_K1_A0.npz weight=0 maxit=40 ladders=1 close=1 show=0,5 save=$W/states/s4phys name=p128_endLplateau_$J
