# sparse layer basis tests (dense vs sparse kinds, finite DMRG energies, YC12 merged kind), then the YC8 D = 503 two-layer level with sparse merged layers.
cd $E && $P $C/test_sparse_layers.py $E $O/test_sparse_layers_$J.json D=64
cd $E && $P $C/region_test.py $E $O/states_yc8p3_4708582/yc8_D480.pkl $O/region_sparse_D503_$J.json cases=1:0:0 nev=2 maxit=900 residuals=true level_tol=1e-12 hostbg=1 sparse=12
