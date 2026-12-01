# YC8 104, S_z = 1, K = 1: v3r against v3gr on the saved pattern-B triplet (same schedule, same closing rule), then the
# pattern-A and random-start triplets continued with v3gr; one ladder + closings at D = 2400, states saved.
$S cont 9 4 2400 $O/check104_v3r_$J.json $SRC/yc8_104_D2400_startB_t_4680329_Sz1_K1_seed0.npz cls=r
$S cont 9 4 2400 $O/c104_K1B_$J.json $SRC/yc8_104_D2400_startB_t_4680329_Sz1_K1_seed0.npz save=$ST
$S cont 9 4 2400 $O/c104_K1A_$J.json $SRC/yc8_104_D2400_startA_t_4680329_Sz1_K1_seed0.npz $SRC/yc8_104_D2400_t_4680329_Sz1_K1_seed0.npz save=$ST
