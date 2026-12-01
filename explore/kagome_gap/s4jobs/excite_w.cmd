# start states of the window runs at 152 spins (D = 2400 singlet, start B): the singlet with its centre on the
# central ring (layer 12), and the K = 0 flip 'p' there (the flips K = 0 'm', K = 1 'p' and 'm' exist already).
E=$W/states/s4excite; mkdir -p $E
$P $W/code/excite_state.py $V 13 4 $E/x152_c12_id.npz $ST/n152_S_B_4704594_Sz0_K0_B0.npz layer=12 K=0 op=id
$P $W/code/excite_state.py $V 13 4 $E/x152_c12_K0p.npz $ST/n152_S_B_4704594_Sz0_K0_B0.npz layer=12 K=0 op=p
