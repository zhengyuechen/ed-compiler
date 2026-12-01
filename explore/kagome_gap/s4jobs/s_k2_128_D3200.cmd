# the K = 2 - K = 0 singlet difference at 128 spins (6.6e-4) is no larger than the change of either energy from
# D = 2400 to 3200 (7.8e-4 for K = 0).  The K = 2 state continued at D = 3200 (one ladder + closings), to be compared with
# the K = 0 singlet at D = 3200 (a test run, with its mirror image -56.4730999).
$S cont 11 4 3200 $O/d128_S_K2_$J.json $ST/s_k2_128_4704602_Sz0_K2_B0.npz ladders=1 close=12 save=$ST
