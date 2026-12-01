# measurement, <K=0 singlet| D_pi(class, ring) |K=2 singlet>, D = 2400 states, every class of bonds of every
# ring and every row.  128 spins: bra = the K = 0 singlet (start B), kets = the K = 2 state and the mirror image of the bra
# (same sector: class-resolved off-diagonal bond energies); then bra = that mirror image, ket = the K = 2 state.
$P $W/code/cross_k.py $V 11 4 $R/crossk128_s_k2.json $ST/n128_S_B_4683349_Sz0_K0_B0.npz $ST/s_k2_128_4704602_Sz0_K2_B0.npz $M/n128_S_B_4683349_Sz0_K0_B0_M.npz
$P $W/code/cross_k.py $V 11 4 $R/crossk128_sM_k2.json $M/n128_S_B_4683349_Sz0_K0_B0_M.npz $ST/s_k2_128_4704602_Sz0_K2_B0.npz diag=0
