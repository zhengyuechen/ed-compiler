# measurements on the window states of 152 spins, K = 1: class-resolved bond energies (diag), the layer-resolved
# spin response from the K = 0 singlet and its mirror image, <S^2>, and the overlaps among the window states and with the stored states.
WN=$W/states/s4win; X=$W/states/s4track; S0=$ST/n152_S_B_4704594_Sz0_K0_B0.npz; SM=$M/n152_S_B_4704594_Sz0_K0_B0_M.npz; C="$P $W/code/cross_k.py $V 13 4"
$C $R/bonds_w1_152_K1p_4706913.json $WN/w1_152_K1p_4706913.npz
$C $R/spin_w1_152_K1p_4706913.json $WN/w1_152_K1p_4706913.npz $S0 $SM what=spin
$C $R/bonds_w2e_152_K1p_4706913.json $WN/w2e_152_K1p_4706913.npz
$C $R/spin_w2e_152_K1p_4706913.json $WN/w2e_152_K1p_4706913.npz $S0 $SM what=spin
$C $R/bonds_w2f_152_K1p_4706918.json $WN/w2f_152_K1p_4706918.npz
$C $R/spin_w2f_152_K1p_4706918.json $WN/w2f_152_K1p_4706918.npz $S0 $SM what=spin
$C $R/bonds_w1_152_K1m_4706916.json $WN/w1_152_K1m_4706916.npz
$C $R/spin_w1_152_K1m_4706916.json $WN/w1_152_K1m_4706916.npz $S0 $SM what=spin
$C $R/bonds_w2e_152_K1m_4706916.json $WN/w2e_152_K1m_4706916.npz
$C $R/spin_w2e_152_K1m_4706916.json $WN/w2e_152_K1m_4706916.npz $S0 $SM what=spin
$C $R/bonds_w2f_152_K1m_4706920.json $WN/w2f_152_K1m_4706920.npz
$C $R/spin_w2f_152_K1m_4706920.json $WN/w2f_152_K1m_4706920.npz $S0 $SM what=spin
(cd $R && $P ${EDC_ROOT}/dmrg_gpu/code/explore/second_state/spin_of_saved.py ${EDC_ROOT}/dmrg_gpu/code/explore/outside-reply-dmrg-reuse/package $WN/w1_152_K1p_4706913.npz $WN/w2e_152_K1p_4706913.npz $WN/w2f_152_K1p_4706918.npz $WN/w1_152_K1m_4706916.npz $WN/w2e_152_K1m_4706916.npz $WN/w2f_152_K1m_4706920.npz  > spin2_K1.txt 2>&1; mv spin_of_saved.json spin2_K1.json; tail -8 spin2_K1.txt)
$C $R/ovl_K1.json $WN/w2e_152_K1p_4706913.npz $WN/w1_152_K1p_4706913.npz $WN/w2f_152_K1p_4706918.npz $WN/w2e_152_K1m_4706916.npz $WN/w2f_152_K1m_4706920.npz $WN/w1_152_K1m_4706916.npz $ST/n152_K1_C_4704592_Sz1_K1_C0.npz $M/n152_K1_C_4704592_Sz1_K1_C0_M.npz $ST/n152_K1_A_4704591_Sz1_K1_A0.npz $M/n152_K1_A_4704591_Sz1_K1_A0_M.npz what=norm kop=1 diag=0
