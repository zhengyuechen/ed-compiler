# measurements on the window states of 152 spins, K = 0: class-resolved bond energies (diag), the layer-resolved
# spin response from the K = 0 singlet and its mirror image, <S^2>, and the overlaps among the window states and with the stored states.
WN=$W/states/s4win; X=$W/states/s4track; S0=$ST/n152_S_B_4704594_Sz0_K0_B0.npz; SM=$M/n152_S_B_4704594_Sz0_K0_B0_M.npz; C="$P $W/code/cross_k.py $V 13 4"
$C $R/bonds_w1_152_K0m_4706912.json $WN/w1_152_K0m_4706912.npz
$C $R/spin_w1_152_K0m_4706912.json $WN/w1_152_K0m_4706912.npz $S0 $SM what=spin
$C $R/bonds_w2e_152_K0m_4706912.json $WN/w2e_152_K0m_4706912.npz
$C $R/spin_w2e_152_K0m_4706912.json $WN/w2e_152_K0m_4706912.npz $S0 $SM what=spin
$C $R/bonds_w2f_152_K0m_4706917.json $WN/w2f_152_K0m_4706917.npz
$C $R/spin_w2f_152_K0m_4706917.json $WN/w2f_152_K0m_4706917.npz $S0 $SM what=spin
$C $R/bonds_w1_152_K0p_4706915.json $WN/w1_152_K0p_4706915.npz
$C $R/spin_w1_152_K0p_4706915.json $WN/w1_152_K0p_4706915.npz $S0 $SM what=spin
$C $R/bonds_w2e_152_K0p_4706915.json $WN/w2e_152_K0p_4706915.npz
$C $R/spin_w2e_152_K0p_4706915.json $WN/w2e_152_K0p_4706915.npz $S0 $SM what=spin
$C $R/bonds_w2f_152_K0p_4706919.json $WN/w2f_152_K0p_4706919.npz
$C $R/spin_w2f_152_K0p_4706919.json $WN/w2f_152_K0p_4706919.npz $S0 $SM what=spin
(cd $R && $P ${EDC_ROOT}/dmrg_gpu/code/explore/second_state/spin_of_saved.py ${EDC_ROOT}/dmrg_gpu/code/explore/outside-reply-dmrg-reuse/package $WN/w1_152_K0m_4706912.npz $WN/w2e_152_K0m_4706912.npz $WN/w2f_152_K0m_4706917.npz $WN/w1_152_K0p_4706915.npz $WN/w2e_152_K0p_4706915.npz $WN/w2f_152_K0p_4706919.npz  > spin2_K0.txt 2>&1; mv spin_of_saved.json spin2_K0.json; tail -8 spin2_K0.txt)
$C $R/ovl_K0.json $WN/w2e_152_K0m_4706912.npz $WN/w1_152_K0m_4706912.npz $WN/w2f_152_K0m_4706917.npz $WN/w2e_152_K0p_4706915.npz $WN/w2f_152_K0p_4706919.npz $WN/w1_152_K0p_4706915.npz $ST/n152_K0_C_4704596_Sz1_K0_C0.npz $X/t152_K0C_4705886.npz $X/cen152_K0m_c12_4706533.npz $X/cen152_K0m_c10_4706534.npz what=norm kop=0 diag=0
