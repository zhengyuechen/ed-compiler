# part 3: spin response and <S^2> of the targeted-test and lower-D states (the first attempt, a test run, had these lines malformed).
WN=$W/states/s4win; S0=$ST/n152_S_B_4704594_Sz0_K0_B0.npz; SM=$M/n152_S_B_4704594_Sz0_K0_B0_M.npz; C="$P $W/code/cross_k.py $V 13 4"
$C $R/spin_wa_152_K0p_4707107.json $WN/wa_152_K0p_4707107.npz $S0 $SM what=spin
$C $R/spin_wb_152_K0p_4707107.json $WN/wb_152_K0p_4707107.npz $S0 $SM what=spin
$C $R/spin_wa_152_K1p_4707108.json $WN/wa_152_K1p_4707108.npz $S0 $SM what=spin
$C $R/spin_wb_152_K1p_4707108.json $WN/wb_152_K1p_4707108.npz $S0 $SM what=spin
$C $R/spin_w2d1600_152_K0p_4707109.json $WN/w2d1600_152_K0p_4707109.npz $S0 $SM what=spin
$C $R/spin_w2d1600_152_K1p_4707110.json $WN/w2d1600_152_K1p_4707110.npz $S0 $SM what=spin
(cd $R && $P ${EDC_ROOT}/dmrg_gpu/code/explore/second_state/spin_of_saved.py ${EDC_ROOT}/dmrg_gpu/code/explore/outside-reply-dmrg-reuse/package $WN/wa_152_K0p_4707107.npz $WN/wb_152_K0p_4707107.npz $WN/wa_152_K1p_4707108.npz $WN/wb_152_K1p_4707108.npz $WN/w2d1600_152_K0p_4707109.npz $WN/w2d1600_152_K1p_4707110.npz $WN/w1c_152_K0m_4707039.npz > spin2_Ky.txt 2>&1; mv spin_of_saved.json spin2_Ky.json; tail -8 spin2_Ky.txt)
