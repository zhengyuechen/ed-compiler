cd $E && $P test_uexc_gpu.py
cd $E && $P $C/cmp_lean.py $E $O/states_yc8s_4708051/yc8_D240.pkl merged=0
cd $E && $P $C/cmp_lean.py $E $O/states_yc8s_4708051/yc8_D240.pkl merged=1 cases=1:0:0
cd $E && $P $C/region_test.py $E $O/states_yc8p6_4710254/yc8_D1200.pkl $O/region_yc8_D1200_$J.json cases=1:0:0,0:2:1 nev=2 maxit=900 residuals=true level_tol=1e-12
cd $E && $P $C/region_test.py $E $O/states_yc8p5_4709791/yc8_D960.pkl $O/region_yc8_D960_$J.json cases=1:0:0,0:2:1 nev=2 maxit=900 residuals=true level_tol=1e-12
cd $E && $P $C/region_test.py $E $O/states_yc8p4_4708764/yc8_D800.pkl $O/region_yc8_D800_$J.json cases=1:0:0,0:2:1 nev=2 maxit=900 residuals=true level_tol=1e-12
