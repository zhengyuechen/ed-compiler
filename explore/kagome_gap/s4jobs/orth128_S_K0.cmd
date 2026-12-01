# 128 spins, S_z = 0, K = 0, D = 2400: the next state orthogonal to the K = 0 singlet and its mirror image
# (weight 4), from the random-start singlet.  A third low K = 0 singlet, or nothing below the triplet (0.138 at K = 0)?
$P $V/explore/kagome_gap/s4_orth.py $V 11 4 2400 $O/o128_S_K0_$J.json $ST/n128_S_random_4683349_Sz0_K0_random0.npz $ST/n128_S_B_4683349_Sz0_K0_B0.npz $ST/mirror/n128_S_B_4683349_Sz0_K0_B0_M.npz weight=4 maxit=24 ladders=2 close=12 save=$W/states/s4track name=o128_S_K0_$J
