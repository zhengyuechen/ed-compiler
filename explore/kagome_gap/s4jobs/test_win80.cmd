# GPU check of s4_window.py on 80 spins (7 rings, 13 layers), D = 600: singlet, the lowest K = 0 and K = 1 triplets of the
# whole cylinder, the central flips, then the nested windows 4-8, 2-10 and 0-12 (each started from the smaller one), and the
# singlet re-optimised in the window 4-8.
T=$W/states/s4test; mkdir -p $T
$S new 7 4 600 $O/tw_s80_$J.json sz=0 K=0 start=B seed=0 save=$T
$S new 7 4 600 $O/tw_t80K0_$J.json sz=1 K=0 start=B seed=0 save=$T
$S new 7 4 600 $O/tw_t80K1_$J.json sz=1 K=1 start=B seed=0 save=$T
$P $W/code/excite_state.py $V 7 4 $T/tw_x80_K0m_$J.npz $T/tw_s80_${J}_Sz0_K0_B0.npz layer=6 K=0 op=m
$P $W/code/excite_state.py $V 7 4 $T/tw_x80_K1p_$J.npz $T/tw_s80_${J}_Sz0_K0_B0.npz layer=6 K=1 op=p
$P $W/code/excite_state.py $V 7 4 $T/tw_x80_id_$J.npz $T/tw_s80_${J}_Sz0_K0_B0.npz layer=6 K=0 op=id
$P $W/code/s4_window.py $V 7 4 600 $O/tw_w1_K0_$J.json $T/tw_x80_K0m_$J.npz 4 8 ladders=1 close=8 save=$T name=tw_w1_K0_$J
$P $W/code/s4_window.py $V 7 4 600 $O/tw_w2_K0_$J.json $T/tw_w1_K0_$J.npz 2 10 ladders=1 close=8 save=$T name=tw_w2_K0_$J
$P $W/code/s4_window.py $V 7 4 600 $O/tw_w3_K0_$J.json $T/tw_w2_K0_$J.npz 0 12 ladders=1 close=8 save=$T name=tw_w3_K0_$J
$P $W/code/s4_window.py $V 7 4 600 $O/tw_w1_K1_$J.json $T/tw_x80_K1p_$J.npz 4 8 ladders=1 close=8 save=$T name=tw_w1_K1_$J
$P $W/code/s4_window.py $V 7 4 600 $O/tw_w2_K1_$J.json $T/tw_w1_K1_$J.npz 2 10 ladders=1 close=8 save=$T name=tw_w2_K1_$J
$P $W/code/s4_window.py $V 7 4 600 $O/tw_w1_S_$J.json $T/tw_x80_id_$J.npz 4 8 ladders=1 close=8 save=$T name=tw_w1_S_$J
