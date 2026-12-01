# YC8 80 spins (7 rings; like 11 rings, 3 mod 4), D = 2400, v3gv: singlet (B, random) and the K = 1 triplet from four starts.
# Question: is the 128-spin gap (>= 0.1349, against 0.1303-0.1312 at 56 and 104 spins) a matter of length or of the
# number of rings?
$S new 7 4 2400 $O/n80_S_B_$J.json sz=0 K=0 start=B seed=0 save=$ST
$S new 7 4 2400 $O/n80_S_random_$J.json sz=0 K=0 start=random seed=0 save=$ST
$S new 7 4 2400 $O/n80_K1_A_$J.json sz=1 K=1 start=A seed=0 save=$ST
$S new 7 4 2400 $O/n80_K1_B_$J.json sz=1 K=1 start=B seed=0 save=$ST
$S new 7 4 2400 $O/n80_K1_random_$J.json sz=1 K=1 start=random seed=0 save=$ST
