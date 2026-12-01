# K = 0 spin flips, the difference 'm' of the two sublattices of a ring (the operator that carries the response
# of the central K = 0 triplets: 4.6e-3 on the central ring at 104 spins, 2.0e-3 on each of the rings next to the centre at
# 128 spins).  104 spins: layer 8; 128: layers 10 and 8; 152: layers 12 and 10.
E=$W/states/s4excite; mkdir -p $E
$P $W/code/excite_state.py $V 9 4 $E/x104_c8_K0m.npz $ST/c104_S_4683332_yc8_104_D2400_startA_s_4680329_Sz0_K0_seed0.npz layer=8 K=0 op=m
$P $W/code/excite_state.py $V 11 4 $E/x128_c10_K0m.npz $ST/n128_S_B_4683349_Sz0_K0_B0.npz layer=10 K=0 op=m
$P $W/code/excite_state.py $V 11 4 $E/x128_c8_K0m.npz $ST/n128_S_B_4683349_Sz0_K0_B0.npz layer=8 K=0 op=m
$P $W/code/excite_state.py $V 13 4 $E/x152_c12_K0m.npz $ST/n152_S_B_4704594_Sz0_K0_B0.npz layer=12 K=0 op=m
$P $W/code/excite_state.py $V 13 4 $E/x152_c10_K0m.npz $ST/n152_S_B_4704594_Sz0_K0_B0.npz layer=10 K=0 op=m
