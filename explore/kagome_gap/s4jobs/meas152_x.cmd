# part 3: measurements on the states of the targeted test (windows 6-14 and 10-18) and of the lower-D control: layer-resolved
# spin response from the singlet and its mirror image, <S^2>, class-resolved bond energies of the four targeted-test states.
WN=$W/states/s4win; S0=$ST/n152_S_B_4704594_Sz0_K0_B0.npz; SM=$M/n152_S_B_4704594_Sz0_K0_B0_M.npz; C="$P $W/code/cross_k.py $V 13 4"
$C $R/spin_wa_152_K0p_4707107 wb_152_K0p_4707107 wa_152_K1p_4707108 wb_152_K1p_4707108 w2d1600_152_K0p_4707109 w2d1600_152_K1p_4707110.json $WN/wa_152_K0p_4707107 wb_152_K0p_4707107 wa_152_K1p_4707108 wb_152_K1p_4707108 w2d1600_152_K0p_4707109 w2d1600_152_K1p_4707110.npz $S0 $SM what=spin
(cd $R && $P ${EDC_ROOT}/dmrg_gpu/code/explore/second_state/spin_of_saved.py ${EDC_ROOT}/dmrg_gpu/code/explore/outside-reply-dmrg-reuse/package $WN/wa_152_K0p_4707107 wb_152_K0p_4707107 wa_152_K1p_4707108 wb_152_K1p_4707108 w2d1600_152_K0p_4707109 w2d1600_152_K1p_4707110.npz $WN/w1c_152_K0m_4707039.npz  > spin2_Kx.txt 2>&1; mv spin_of_saved.json spin2_Kx.json; tail -8 spin2_Kx.txt)
$C $R/bonds_wa_152_K0p_4707107.json $WN/wa_152_K0p_4707107.npz
$C $R/bonds_wb_152_K0p_4707107.json $WN/wb_152_K0p_4707107.npz
$C $R/bonds_wa_152_K1p_4707108.json $WN/wa_152_K1p_4707108.npz
$C $R/bonds_wb_152_K1p_4707108.json $WN/wb_152_K1p_4707108.npz
