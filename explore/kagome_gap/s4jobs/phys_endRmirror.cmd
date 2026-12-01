# question 3: does the sweep order (every sweep starts at the left end) decide that the end-lengthened runs end on the
# left?  The exact mirror image of the right-end-lengthened start, same schedule as a test run (two ladders + 12 closings).  If
# the method has no preference the result is the mirror image of that run.  One H100.
$P $V/explore/kagome_gap/s4_orth.py $V 11 4 2400 $O/p128_endRmirror_$J.json $W/states/s4phys/len128_c104_K1B_endR_M.npz $ST/c128_K1_4684114_n128_K1_A_4683348_Sz1_K1_A0.npz $ST/mirror/c128_K1_4684114_n128_K1_A_4683348_Sz1_K1_A0_M.npz $W/states/s4track/t128_B_4685286.npz $ST/mirror/t128_B_4685286_M.npz $ST/n128_K1_C_4683696_Sz1_K1_C0.npz weight=0 maxit=40 ladders=2 close=12 show=0,5 save=$W/states/s4phys name=p128_endRmirror_$J
