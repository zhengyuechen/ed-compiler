# YC8 128 spins at D = 3200 (frozen v3gu), from the saved D = 2400 state c128_K1_4684114_n128_K1_A_4683348_Sz1_K1_A0:
# first two sweeps as a check that the largest layer can be solved on this card (preflight.py, nothing saved), then the
# continuation with the ladder twice + closings, saved (the schedule of the 104-spin D = 3200 runs, a test run).
$P $W/code/preflight.py $V 11 4 3200 $ST/c128_K1_4684114_n128_K1_A_4683348_Sz1_K1_A0.npz && $S cont 11 4 3200 $O/d128_K1A_$J.json $ST/c128_K1_4684114_n128_K1_A_4683348_Sz1_K1_A0.npz ladders=2 save=$ST
