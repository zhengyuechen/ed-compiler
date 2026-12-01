# the one targeted test: the probe and one interface fixed, the other interface moved by one axial period (four layers).
# Start: the converged W1 state (layers 10-14) of a test run.  Window A = layers 6-14 (left cut moved out to the W2 cut, right cut
# of W1 kept); window B = layers 10-18 (right cut moved out, left cut of W1 kept).  D = 2400.
$P $W/code/s4_window.py $V 13 4 2400 $O/wa_152_K0p_$J.json $W/states/s4win/w1_152_K0p_4706915.npz 6 14 ladders=2 close=40 save=$W/states/s4win name=wa_152_K0p_$J
$P $W/code/s4_window.py $V 13 4 2400 $O/wb_152_K0p_$J.json $W/states/s4win/w1_152_K0p_4706915.npz 10 18 ladders=2 close=40 save=$W/states/s4win name=wb_152_K0p_$J
