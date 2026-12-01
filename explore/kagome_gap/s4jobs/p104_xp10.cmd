# YC8 104, D = 2400, single left end: H0 + (+0.1) B_L (v3gu, rehash).  The D = 2400 continued states and their mirror images
# followed into the changed Hamiltonian with one ladder + closings: K = 1 (B, B', A, A'), the singlets (A, B), K = 0 (A0, A0').
# x = 0 is the control: the same processing without a change, for the drift at fixed D.
$S cont 9 4 2400 $O/p104_K1_xp10_$J.json $ST/c104_K1B_4683331_yc8_104_D2400_startB_t_4680329_Sz1_K1_seed0.npz $ST/mirror/c104_K1B_4683331_yc8_104_D2400_startB_t_4680329_Sz1_K1_seed0_M.npz $ST/c104_K1A_4683331_yc8_104_D2400_startA_t_4680329_Sz1_K1_seed0.npz $ST/mirror/c104_K1A_4683331_yc8_104_D2400_startA_t_4680329_Sz1_K1_seed0_M.npz rehash=1 endL=+0.1 save=$ST/endL
$S cont 9 4 2400 $O/p104_S_xp10_$J.json $ST/c104_S_4683332_yc8_104_D2400_startA_s_4680329_Sz0_K0_seed0.npz $ST/c104_S_4683332_yc8_104_D2400_startB_s_4680329_Sz0_K0_seed0.npz rehash=1 endL=+0.1 save=$ST/endL
$S cont 9 4 2400 $O/p104_K0_xp10_$J.json $ST/c104_K0_4683333_yc8_104_D2400_startA_t0_4681924_Sz1_K0_seed0.npz $ST/mirror/c104_K0_4683333_yc8_104_D2400_startA_t0_4681924_Sz1_K0_seed0_M.npz rehash=1 endL=+0.1 save=$ST/endL
