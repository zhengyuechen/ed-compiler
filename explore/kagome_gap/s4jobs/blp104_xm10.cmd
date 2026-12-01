# YC8 104, D = 2400, H0 + (-0.1) B_L: S, H(x) and B_L in the span of the states followed into the changed Hamiltonian by a test run
# (every pair, no mirror reuse: with a single end changed the end exchange is no symmetry).  K = 1: B, B', A, A';
# singlets A, B; K = 0: A0, A0'.
$BM 9 4 $R/bl_K1.json endL=-0.1 $ST/endL/p104_K1_xm10_4683699_c104_K1B_4683331_yc8_104_D2400_startB_t_4680329_Sz1_K1_seed0.npz $ST/endL/p104_K1_xm10_4683699_c104_K1B_4683331_yc8_104_D2400_startB_t_4680329_Sz1_K1_seed0_M.npz $ST/endL/p104_K1_xm10_4683699_c104_K1A_4683331_yc8_104_D2400_startA_t_4680329_Sz1_K1_seed0.npz $ST/endL/p104_K1_xm10_4683699_c104_K1A_4683331_yc8_104_D2400_startA_t_4680329_Sz1_K1_seed0_M.npz
$BM 9 4 $R/bl_S.json endL=-0.1 $ST/endL/p104_S_xm10_4683699_c104_S_4683332_yc8_104_D2400_startA_s_4680329_Sz0_K0_seed0.npz $ST/endL/p104_S_xm10_4683699_c104_S_4683332_yc8_104_D2400_startB_s_4680329_Sz0_K0_seed0.npz
$BM 9 4 $R/bl_K0.json endL=-0.1 $ST/endL/p104_K0_xm10_4683699_c104_K0_4683333_yc8_104_D2400_startA_t0_4681924_Sz1_K0_seed0.npz $ST/endL/p104_K0_xm10_4683699_c104_K0_4683333_yc8_104_D2400_startA_t0_4681924_Sz1_K0_seed0_M.npz
