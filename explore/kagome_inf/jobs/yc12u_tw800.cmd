# redone on the uniform YC12 state: twist response e(pi/2) - e(pi/4) at D ~ 860 (-0.434401611, gauge error 1e-8), lean, progress every 200 iterations.
cd $E && $P $C/twist_inf.py $E $O/states_yc12u_4738679/yc12_D800.pkl $O/twist_yc12u_D800_$J.json thetas=0.25,0.5 cases=0:0 tol=1e-8 maxit=2500 skip0=1 lean=1 krylov=12 every=200 save=$O/states_yc12utw_D800_$J
