# YC8 D ~ 2050 (4722032 stopped at 3000 iterations, error 6.4e-6) continued with lean VUMPS, then the one-layer K=0 p=0 triplet.
cd $E && $P $C/vumps_continue.py $E $O/states_yc8p10_4722032/yc8_D2000.pkl $O/yc8_D2000_continue_$J.json rounds=3 maxit=1500 xi=0 lean=1 save=$O/states_yc8p10_4722032/yc8_D2000_cont.pkl
cd $E && $P $C/levels.py $E $O/states_yc8p10_4722032/yc8_D2000_cont.pkl $O/levels_D2000_$J.json cases=1:0:0 nev=2 maxit=900 residuals=true level_tol=1e-12
cd $E && $P $C/xi_states.py $E $O/yc8_xi8_$J.json $O/states_yc8p10_4722032/yc8_D2000_cont.pkl sectors=0:0,1:0
