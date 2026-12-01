# F -> 152 spins (a separate question from C -> 152).  The free F (a test run, read
# only) with two rings inserted in the middle.
mkdir -p $W/states/s4len2
$P $W/code/lengthen.py $V $W/states/s4phys/p128_Ffree_4704578.npz 11 4 $W/states/s4len2/len152_p128_Ffree_mid.npz > $R/len152_p128_Ffree_mid.json
