# (the triplet threshold from the central spin response).  Step 1, stored states, 128 spins, D = 2400:
# <triplet| O(layer) |singlet> for the spin flips O of every layer at the triplet's momentum, with the K = 0 singlet and its
# mirror image as kets; and the norms <singlet| O^+ O |singlet> (total weight of the flip).  K = 1: A, N, C, F (free), the
# mirror images of A and F; K = 0: C, A0; K = 2.
X=$W/states/s4track; Y=$W/states/s4phys; S0=$ST/n128_S_B_4683349_Sz0_K0_B0.npz; SM=$M/n128_S_B_4683349_Sz0_K0_B0_M.npz; C="$P $W/code/cross_k.py $V 11 4"
$C $R/norm128_K1.json $S0 $SM what=norm kop=1
$C $R/resp128_K1_A.json $ST/c128_K1_4684114_n128_K1_A_4683348_Sz1_K1_A0.npz $S0 $SM what=spin
$C $R/resp128_K1_N.json $X/t128_B_4685286.npz $S0 $SM what=spin
$C $R/resp128_K1_C.json $ST/n128_K1_C_4683696_Sz1_K1_C0.npz $S0 $SM what=spin
$C $R/resp128_K1_F.json $Y/p128_Ffree_4704578.npz $S0 $SM what=spin
$C $R/resp128_K1_AM.json $M/c128_K1_4684114_n128_K1_A_4683348_Sz1_K1_A0_M.npz $S0 $SM what=spin
$C $R/resp128_K1_FM.json $Y/p128_Ffree_4704578_M.npz $S0 $SM what=spin
$C $R/norm128_K0.json $S0 $SM what=norm kop=0
$C $R/resp128_K0_C.json $ST/n128_K0_C_4683697_Sz1_K0_C0.npz $S0 $SM what=spin
$C $R/resp128_K0_A.json $ST/n128_K0_A_4683697_Sz1_K0_A0.npz $S0 $SM what=spin
$C $R/norm128_K2.json $S0 $SM what=norm kop=2
$C $R/resp128_K2.json $ST/k2_128_4685290_Sz1_K2_random0.npz $S0 $SM what=spin
