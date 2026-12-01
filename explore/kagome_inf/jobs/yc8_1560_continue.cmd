# 5.4 background control: the YC8 D ~ 1582 state (4718052, gauge error 8.1e-6) continued by VUMPS to convergence, then the same-state one/two-layer triplet.
cd $E && $P $C/vumps_continue.py $E $O/states_yc8p9_4718052/yc8_D1560.pkl $O/yc8_D1560_continue_$J.json rounds=3 maxit=1500 xi=0 save=$O/states_yc8p9_4718052/yc8_D1560_cont.pkl
cd $E && $P $C/region_test.py $E $O/states_yc8p9_4718052/yc8_D1560_cont.pkl $O/region_yc8_D1560cont_$J.json cases=1:0:0 nev=2 maxit=900 residuals=true level_tol=1e-12 memhook=1 hostbg=1 slab=4
