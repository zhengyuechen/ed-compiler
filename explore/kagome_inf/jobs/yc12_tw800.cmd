# YC12 twist response e(pi/2) - e(pi/4) at D = 800 with a 24 h limit (in 4731549 it ran out of device memory with batched buffers: lean=1, krylov=12); waits for 4731549.
cd $E && $P $C/twist_inf.py $E $O/states_yc12_4731549/yc12_D800.pkl $O/twist_yc12_D800_$J.json thetas=0.25,0.5 cases=0:0 tol=1e-8 maxit=2000 skip0=1 lean=1 krylov=12 every=100 save=$O/states_yc12tw_D800_$J
