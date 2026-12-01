# the small-window K = 0 run of a test run stopped at its cap of 12 closing sweeps still falling 1e-5 per sweep
# (3 of 9 solves above tolerance).  Continued in the same window without expansion, up to 60 closing sweeps.
$P $W/code/s4_window.py $V 13 4 2400 $O/w1c_152_K0m_$J.json $W/states/s4win/w1_152_K0m_4706912.npz 10 14 ladders=0 close=60 save=$W/states/s4win name=w1c_152_K0m_$J
