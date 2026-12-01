# the missing K = 2 triplets, D = 2400: 80 spins (starts B, random) and 56 spins (starts B, A; the old 56-spin value
# 0.152366 came from one unconverged random start).
$S new 7 4 2400 $O/k2_80_B_$J.json sz=1 K=2 start=B seed=0 save=$ST
$S new 7 4 2400 $O/k2_80_random_$J.json sz=1 K=2 start=random seed=0 save=$ST
$S new 5 4 2400 $O/k2_56_B_$J.json sz=1 K=2 start=B seed=0 save=$ST
$S new 5 4 2400 $O/k2_56_A_$J.json sz=1 K=2 start=A seed=0 save=$ST
