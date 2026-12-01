# is there a low S_z = 0 state at K = 1 too (the K = 2 one is 0.0033 / 0.0007 above the K = 0 singlet at
# 104 / 128 spins)?  S_z = 0, K = 1, D = 2400, start B.  A triplet shows up here at its own gap (0.13), a singlet below it.
$S new 9 4 2400 $O/s_k1_104_$J.json sz=0 K=1 start=B seed=0 save=$ST
$S new 11 4 2400 $O/s_k1_128_$J.json sz=0 K=1 start=B seed=0 save=$ST
