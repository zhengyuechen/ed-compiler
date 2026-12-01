cd $E && $P $C/region_test.py $E $O/states_yc8s_4708051/yc8_D240.pkl $O/region_hostbg_D240_$J.json cases=1:0:0 nev=2 maxit=900 residuals=true level_tol=1e-12 memhook=1 hostbg=1
cd $E && $P $C/region_test.py $E $O/states_yc8p6_4710254/yc8_D1200.pkl $O/region_yc8_D1200h_$J.json cases=1:0:0,0:2:1 nev=2 maxit=900 residuals=true level_tol=1e-12 memhook=1 hostbg=1
