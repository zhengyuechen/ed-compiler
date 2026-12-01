# S_z = 0, K = 2 at D = 2400: an independent (random) start at 128 spins, and 56 spins (start B) for the
# length series.
$S new 11 4 2400 $O/s_k2_128_random_$J.json sz=0 K=2 start=random seed=0 save=$ST
$S new 5 4 2400 $O/s_k2_56_$J.json sz=0 K=2 start=B seed=0 save=$ST
