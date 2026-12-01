cd $E && $P test_umps_gpu.py
cd $E && $P test_uexc_gpu.py
cd $E && $P test_ublock.py
cd $E && $P $C/region_test.py $E $O/states_yc8s_4708051/yc8_D240.pkl $O/region_slab_D240_$J.json cases=1:0:0 nev=2 maxit=900 residuals=true level_tol=1e-12 memhook=1 hostbg=1 slab=0.02
cd $E && $P $C/region_test.py $E $O/states_yc8p6_4710254/yc8_D1200.pkl $O/region_slab_D1200_$J.json cases=1:0:0 nev=2 maxit=900 residuals=true level_tol=1e-12 memhook=1 hostbg=1 slab=8
