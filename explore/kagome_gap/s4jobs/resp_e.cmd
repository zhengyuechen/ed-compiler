# part 1, missing data: the response of the 152-spin K = 0 one-sided states found by the free optimisations from the central
# flip (0.14171; 4706533: 0.14497), and of the 152-spin K = 1 state of the free optimisation.
X=$W/states/s4track; S0=$ST/n152_S_B_4704594_Sz0_K0_B0.npz; SM=$M/n152_S_B_4704594_Sz0_K0_B0_M.npz; C="$P $W/code/cross_k.py $V 13 4"
$C $R/resp152_K0_c10.json $X/cen152_K0m_c10_4706534.npz $S0 $SM what=spin
$C $R/resp152_K0_c12.json $X/cen152_K0m_c12_4706533.npz $S0 $SM what=spin
$C $R/ovl152_K0_onesided.json $X/cen152_K0m_c10_4706534.npz $X/cen152_K0m_c12_4706533.npz $X/t152_K0C_4705886.npz $ST/n152_K0_C_4704596_Sz1_K0_C0.npz what=norm kop=0 diag=0
