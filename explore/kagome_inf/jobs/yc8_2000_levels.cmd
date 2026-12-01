# YC8 D ~ 2050: one-layer K=0 p=0 triplet and xi on the state after one continuation round (gauge error 6.0e-6; VUMPS stagnates).
cd $E && $P $C/levels.py $E $O/states_yc8p10_4722032/yc8_D2000_cont.pkl $O/levels_D2000_$J.json cases=1:0:0 nev=2 maxit=900 residuals=true level_tol=1e-12
cd $E && $P $C/xi_states.py $E $O/yc8_xi8_$J.json $O/states_yc8p10_4722032/yc8_D2000_cont.pkl sectors=0:0,1:0 lean=1
