# 152 spins, S_z = 1, K = 1, D = 2400: the 128-spin two-sided state F (free version, physics study 4704578)
# with two rings inserted in the middle, continued freely (weight 0); overlaps with the stored 152-spin one-sided states
# (lowest, its mirror image, second type) are only watched.
$P $V/explore/kagome_gap/s4_orth.py $V 13 4 2400 $O/t152_F_$J.json $W/states/s4len2/len152_p128_Ffree_mid.npz $ST/n152_K1_C_4704592_Sz1_K1_C0.npz $ST/mirror/n152_K1_C_4704592_Sz1_K1_C0_M.npz $ST/n152_K1_A_4704591_Sz1_K1_A0.npz weight=0 maxit=40 ladders=2 close=12 show=9,14 save=$W/states/s4track name=t152_F_$J
