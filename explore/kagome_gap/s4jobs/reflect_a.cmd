# (every K = 2 level of an odd-ring YC8 cylinder is a pair; the partner is the image under the reflection P).
# 128 spins, D = 2400.  phi2 = P applied to the end-exchanged image of the K = 2 state psi2 (orthogonal to psi2 by
# symmetry); also P psi2 and P of the K = 0 singlet.  Then <K=0| D_pi |phi2> for the K = 0 state and its mirror image, the
# overlaps of the K = 0 states with P(K = 0 state), and inside K = 2: psi2 against phi2, P psi2 and the random-start state.
X=$W/states/s4/reflect; mkdir -p $X
$P $W/code/reflect_state.py $V 11 4 $X $M/s_k2_128_4704602_Sz0_K2_B0_M.npz $ST/s_k2_128_4704602_Sz0_K2_B0.npz $ST/n128_S_B_4683349_Sz0_K0_B0.npz
$P $W/code/cross_k.py $V 11 4 $R/crossk128_s_k2partner.json $ST/n128_S_B_4683349_Sz0_K0_B0.npz $X/s_k2_128_4704602_Sz0_K2_B0_M_P.npz $X/n128_S_B_4683349_Sz0_K0_B0_P.npz diag=0
$P $W/code/cross_k.py $V 11 4 $R/crossk128_sM_k2partner.json $M/n128_S_B_4683349_Sz0_K0_B0_M.npz $X/s_k2_128_4704602_Sz0_K2_B0_M_P.npz $X/n128_S_B_4683349_Sz0_K0_B0_P.npz diag=0
$P $W/code/cross_k.py $V 11 4 $R/crossk128_k2_checks.json $ST/s_k2_128_4704602_Sz0_K2_B0.npz $X/s_k2_128_4704602_Sz0_K2_B0_M_P.npz $X/s_k2_128_4704602_Sz0_K2_B0_P.npz $ST/s_k2_128_random_4705884_Sz0_K2_random0.npz diag=0
