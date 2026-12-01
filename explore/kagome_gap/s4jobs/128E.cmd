# YC8 128 spins (v3gv): start E (magnetisation pushed towards both ends in the warm-up), S_z = 1, K = 1 and K = 0, D = 2400,
# ladder twice + closings.
$S new 11 4 2400 $O/n128_K1_E_$J.json sz=1 K=1 start=E seed=0 save=$ST
$S new 11 4 2400 $O/n128_K0_E_$J.json sz=1 K=0 start=E seed=0 save=$ST
