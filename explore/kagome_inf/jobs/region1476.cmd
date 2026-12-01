cd $E && $P $C/region_test.py $E $O/states_yc8s_4708051/yc8_D240.pkl $O/region_slabB_D240_$J.json cases=1:0:0 nev=2 maxit=900 residuals=true level_tol=1e-12 memhook=1 hostbg=1 slab=0.02
cd $E && $P $C/region_test.py $E $O/states_yc8p8_4712279/yc8_D1440.pkl $O/region_yc8_D1440s_$J.json cases=1:0:0,0:2:1 nev=2 maxit=900 residuals=true level_tol=1e-12 memhook=1 hostbg=1 slab=8
