# is the K = 0 DMRG singlet chiral?  Its image under the reflection P (= its complex conjugate in the engine's basis) has
# the same overlap with it as its end-exchanged image (128 spins: +0.0096203 both; 104: -0.173699 both).  Scalar chirality
# S_i.(S_j x S_k) of every class of triangles, D = 2400: the state, its mirror image, and the element between them.
$P $W/code/cross_k.py $V 11 4 $R/chi128_S.json $ST/n128_S_B_4683349_Sz0_K0_B0.npz $M/n128_S_B_4683349_Sz0_K0_B0_M.npz what=chi
$P $W/code/cross_k.py $V 13 4 $R/chi152_S.json $ST/n152_S_B_4704594_Sz0_K0_B0.npz $M/n152_S_B_4704594_Sz0_K0_B0_M.npz what=chi
