# YC8 56 spins (5 rings), D = 2400, end bonds x -0.25 (bonds inside both end rings and between each end ring and its
# neighbouring layer scaled by 1 + x): singlet K = 0, triplets K = 1 and K = 0, starts B and random, states saved.
# One out.json per run (stage4.py new rewrites its out file).
$S new 5 4 2400 $O/end56m25_${J}_Sz0K0B.json sz=0 K=0 start=B seed=0 end=-0.25 save=$W/states/s4end
$S new 5 4 2400 $O/end56m25_${J}_Sz1K1B.json sz=1 K=1 start=B seed=0 end=-0.25 save=$W/states/s4end
$S new 5 4 2400 $O/end56m25_${J}_Sz1K0B.json sz=1 K=0 start=B seed=0 end=-0.25 save=$W/states/s4end
$S new 5 4 2400 $O/end56m25_${J}_Sz0K0random.json sz=0 K=0 start=random seed=0 end=-0.25 save=$W/states/s4end
$S new 5 4 2400 $O/end56m25_${J}_Sz1K1random.json sz=1 K=1 start=random seed=0 end=-0.25 save=$W/states/s4end
$S new 5 4 2400 $O/end56m25_${J}_Sz1K0random.json sz=1 K=0 start=random seed=0 end=-0.25 save=$W/states/s4end
