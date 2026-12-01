# double-window experiment, 152 spins (25 layers, 0-24), zero twist, D = 2400, outside tensors = the K = 0 singlet
# (start B, a test run).  Start: the flip K1p on the central ring (layer 12).  Window W1 = layers 10-14 (rings 5-7), then
# window W2 = layers 6-18 (rings 3-9) started from the W1 state (its first energy must equal the last of W1).
$P $W/code/s4_window.py $V 13 4 2400 $O/w1_152_K1p_$J.json $W/states/s4excite/x152_c12_K1p.npz 10 14 ladders=2 close=40 save=$W/states/s4win name=w1_152_K1p_$J
$P $W/code/s4_window.py $V 13 4 2400 $O/w2e_152_K1p_$J.json $W/states/s4win/w1_152_K1p_$J.npz 6 18 ladders=2 close=40 save=$W/states/s4win name=w2e_152_K1p_$J
