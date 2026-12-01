# the 104-spin singlet at D = 3200 (a test run: 6 of 33 solves above tolerance) with a long closing: up to 40
# closing sweeps, no expansion, so that the D = 3200 gaps get a converged reference.
$S cont 9 4 3200 $O/f104_S_$J.json $ST/e104_S_4684719_d104_S_4683694_c104_S_4683332_yc8_104_D2400_startA_s_4680329_Sz0_K0_seed0.npz ladders=0 close=40 save=$ST
