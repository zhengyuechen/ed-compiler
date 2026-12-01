# YC8 104, S_z = 1, K = 1, D = 3200: mirror images of B and A, then S, H in the span {B, B', A, A'} (mirror
# reuse; the leading block {B, B'} is finished first).
$MI 9 4 $M $ST/d104_K1_4683693_c104_K1B_4683331_yc8_104_D2400_startB_t_4680329_Sz1_K1_seed0.npz $ST/d104_K1_4683693_c104_K1A_4683331_yc8_104_D2400_startA_t_4680329_Sz1_K1_seed0.npz
$RZ 9 4 $R/ritz_K1_D3200.json mirror $ST/d104_K1_4683693_c104_K1B_4683331_yc8_104_D2400_startB_t_4680329_Sz1_K1_seed0.npz $M/d104_K1_4683693_c104_K1B_4683331_yc8_104_D2400_startB_t_4680329_Sz1_K1_seed0_M.npz $ST/d104_K1_4683693_c104_K1A_4683331_yc8_104_D2400_startA_t_4680329_Sz1_K1_seed0.npz $M/d104_K1_4683693_c104_K1A_4683331_yc8_104_D2400_startA_t_4680329_Sz1_K1_seed0_M.npz
