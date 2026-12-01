# Smoke test of the central-flip search on 32 spins (3 rings), D = 400: singlet, lowest K = 1 triplet, the spin flip on the
# central ring applied to the singlet, then the free continuation and the attractor run from it (s4_orth_w.py).
T=$W/states/s4test; mkdir -p $T
$S new 3 4 400 $O/test_s32_$J.json sz=0 K=0 start=B seed=0 save=$T
$S new 3 4 400 $O/test_t32_$J.json sz=1 K=1 start=B seed=0 save=$T
ls $T | grep $J
$P $W/code/excite_state.py $V 3 4 $T/x32_$J.npz $T/test_s32_${J}_Sz0_K0_B0.npz layer=2 K=1 op=p
$P $W/code/s4_orth_w.py $V 3 4 400 $O/test_cen32_free_$J.json $T/x32_$J.npz $T/x32_$J.npz $T/test_t32_${J}_Sz1_K1_B0.npz weights=0,0 maxit=40 ladders=1 close=6 save=$T name=test_cen32_free_$J
$P $W/code/s4_orth_w.py $V 3 4 400 $O/test_cen32_att_$J.json $T/x32_$J.npz $T/x32_$J.npz $T/test_t32_${J}_Sz1_K1_B0.npz weights=-0.3,0 maxit=40 ladders=1 close=6 save=$T name=test_cen32_att_$J
$P $W/code/cross_k.py $V 3 4 $O/test_resp32_$J.json $T/test_t32_${J}_Sz1_K1_B0.npz $T/test_s32_${J}_Sz0_K0_B0.npz what=spin
