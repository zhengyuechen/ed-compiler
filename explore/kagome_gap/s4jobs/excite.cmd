# a spin flip of momentum K = 1 on the central ring applied to the K = 0 singlet (sum 'p' and difference 'm' of
# the two sublattices of the ring), as start states of the S_z = 1, K = 1 sector.  104 spins: layer 8; 128: layer 10; 152: 12.
E=$W/states/s4excite; mkdir -p $E
$P $W/code/excite_state.py $V 9 4 $E/x104_c8_K1p.npz $ST/c104_S_4683332_yc8_104_D2400_startA_s_4680329_Sz0_K0_seed0.npz layer=8 K=1 op=p
$P $W/code/excite_state.py $V 9 4 $E/x104_c8_K1m.npz $ST/c104_S_4683332_yc8_104_D2400_startA_s_4680329_Sz0_K0_seed0.npz layer=8 K=1 op=m
$P $W/code/excite_state.py $V 11 4 $E/x128_c10_K1p.npz $ST/n128_S_B_4683349_Sz0_K0_B0.npz layer=10 K=1 op=p
$P $W/code/excite_state.py $V 11 4 $E/x128_c10_K1m.npz $ST/n128_S_B_4683349_Sz0_K0_B0.npz layer=10 K=1 op=m
$P $W/code/excite_state.py $V 13 4 $E/x152_c12_K1p.npz $ST/n152_S_B_4704594_Sz0_K0_B0.npz layer=12 K=1 op=p
$P $W/code/excite_state.py $V 13 4 $E/x152_c12_K1m.npz $ST/n152_S_B_4704594_Sz0_K0_B0.npz layer=12 K=1 op=m
