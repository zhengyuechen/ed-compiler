# the singlet background: class-resolved bond energies of the D = 2400 singlet and of the singlet re-optimised in the
# two windows; overlaps of the re-optimised singlets with the original and its mirror image.
WN=$W/states/s4win; S0=$ST/n152_S_B_4704594_Sz0_K0_B0.npz; SM=$M/n152_S_B_4704594_Sz0_K0_B0_M.npz; C="$P $W/code/cross_k.py $V 13 4"
$C $R/bonds_S.json $S0
$C $R/bonds_w1_S.json $WN/w1_152_S_4706914.npz $S0 $SM
$C $R/bonds_w2_S.json $WN/w2_152_S_4706914.npz $S0 $SM
