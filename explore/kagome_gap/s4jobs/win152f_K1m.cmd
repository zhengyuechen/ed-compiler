# as win152_K1m, but the large window W2 = layers 6-18 directly from the flip (an independent start for W2).
$P $W/code/s4_window.py $V 13 4 2400 $O/w2f_152_K1m_$J.json $W/states/s4excite/x152_c12_K1m.npz 6 18 ladders=2 close=40 save=$W/states/s4win name=w2f_152_K1m_$J
