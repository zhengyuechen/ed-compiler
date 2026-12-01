cd $E && $P $C/levels.py $E $O/states_yc8p8_4712279/yc8_D1440.pkl $O/levels_pfine_D1440_$J.json cases=1:0:0,1:0:0.05,1:0:0.1,1:0:0.15,1:0:0.25 nev=2 maxit=900 residuals=true level_tol=1e-12
cd $E && $P $C/region_test.py $E $O/states_yc8p3_4708582/yc8_D480.pkl $O/region_pfine_D480_$J.json cases=1:0:0,1:0:0.1,1:0:0.25 nev=2 maxit=900 residuals=true level_tol=1e-12 memhook=1 hostbg=1
