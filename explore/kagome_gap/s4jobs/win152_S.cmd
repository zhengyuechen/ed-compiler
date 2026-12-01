# the singlet background re-optimised inside the same two windows (start: the singlet with its centre on layer 12).
$P $W/code/s4_window.py $V 13 4 2400 $O/w1_152_S_$J.json $W/states/s4excite/x152_c12_id.npz 10 14 ladders=1 close=40 save=$W/states/s4win name=w1_152_S_$J
$P $W/code/s4_window.py $V 13 4 2400 $O/w2_152_S_$J.json $W/states/s4excite/x152_c12_id.npz 6 18 ladders=1 close=40 save=$W/states/s4win name=w2_152_S_$J
