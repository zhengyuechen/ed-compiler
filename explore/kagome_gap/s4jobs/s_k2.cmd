# is the singlet reference really at K = 0?  S_z = 0, K = 2 at 80, 104 and 128 spins, D = 2400, start B (at 104 spins
# and D = 1200 the K = 2 singlet was only 1.9e-3 above K = 0).
$S new 7 4 2400 $O/s_k2_80_$J.json sz=0 K=2 start=B seed=0 save=$ST
$S new 9 4 2400 $O/s_k2_104_$J.json sz=0 K=2 start=B seed=0 save=$ST
$S new 11 4 2400 $O/s_k2_128_$J.json sz=0 K=2 start=B seed=0 save=$ST
