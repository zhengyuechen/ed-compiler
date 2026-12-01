# lower-D control in the same window W2 = layers 6-18: bonds inside the window truncated to D = 1600 (the interface bonds
# keep the D = 2400 singlet basis), started from the converged W1 state of a test run.
$P $W/code/s4_window.py $V 13 4 1600 $O/w2d1600_152_K1p_$J.json $W/states/s4win/w1_152_K1p_4706913.npz 6 18 ladders=2 close=40 save=$W/states/s4win name=w2d1600_152_K1p_$J
