# the K = 1 state of the window 6-14 (0.152722) is lower than every state found in the window 6-18 that contains it
# (lowest 0.154966).  The states of the windows 6-14 and 10-18 evaluated as members of the window 6-18, no sweep: the energy must
# be unchanged.
$P $W/code/s4_window.py $V 13 4 2400 $O/emb_wa_K1p_in_w2_$J.json $W/states/s4win/wa_152_K1p_4707108.npz 6 18 ladders=0 close=0
$P $W/code/s4_window.py $V 13 4 2400 $O/emb_wa_K0p_in_w2_$J.json $W/states/s4win/wa_152_K0p_4707107.npz 6 18 ladders=0 close=0
$P $W/code/s4_window.py $V 13 4 2400 $O/emb_wb_K0p_in_w2_$J.json $W/states/s4win/wb_152_K0p_4707107.npz 6 18 ladders=0 close=0
