# the cut distributions of S_z in the 80-spin mirror Ritz states (K = 1 six states, K = 0 pair, singlet pair), to put the
# central variance of the lowest levels at 80 spins next to 104 and 128.  Read-only on stored states, CPU.
$P $W/code/sz_cut_ritz.py $V 7 4 $W/code/s4jobs/szritz_in/ritz80_S.json $R/szritz_80_S.json $ST/n80_S_B_4684717_Sz0_K0_B0.npz $M/n80_S_B_4684717_Sz0_K0_B0_M.npz
$P $W/code/sz_cut_ritz.py $V 7 4 $W/code/s4jobs/szritz_in/ritz80_K0.json $R/szritz_80_K0.json $ST/n80_K0_A_4684718_Sz1_K0_A0.npz $M/n80_K0_A_4684718_Sz1_K0_A0_M.npz
$P $W/code/sz_cut_ritz.py $V 7 4 $W/code/s4jobs/szritz_in/ritz80_K1.json $R/szritz_80_K1.json $ST/n80_K1_B_4684717_Sz1_K1_B0.npz $M/n80_K1_B_4684717_Sz1_K1_B0_M.npz $ST/n80_K1_A_4684717_Sz1_K1_A0.npz $M/n80_K1_A_4684717_Sz1_K1_A0_M.npz $ST/n80_K1_C_4684718_Sz1_K1_C0.npz $M/n80_K1_C_4684718_Sz1_K1_C0_M.npz
