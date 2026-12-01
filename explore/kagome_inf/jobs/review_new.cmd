cd $E && $P test_umps_gpu.py
cd $E && $P test_uexc_gpu.py
cd $E && $P test_ublock.py
cd $E && $P $C/region_test.py $E $O/states_yc8p5_4709791/yc8_D960.pkl $O/region_new_D960_$J.json cases=1:0:0 nev=2 maxit=900 residuals=true level_tol=1e-12 memhook=1
