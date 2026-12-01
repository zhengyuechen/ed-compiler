# on the uniform YC12 state D ~ 430: twist response e(pi/2) - e(pi/4) (the earlier quantity, redone on the lower state), then one-layer probes K = 0 and K = 3 (300 steps).
cd $E && $P $C/twist_inf.py $E $O/states_yc12br_4737029/yc12_random1_D400.pkl $O/twist_yc12u_D400_$J.json thetas=0.25,0.5 cases=0:0 tol=1e-8 maxit=2000 skip0=1 lean=1 krylov=12 every=200 save=$O/states_yc12utw_D400_$J
cd $E && $P $C/probe_run.py $E $O/states_yc12br_4737029/yc12_random1_D400.pkl $O/probe_yc12u_D400_$J.json probes=total,ab,abc ps=0,0.1 m=300 space=one check=1 log=100
cd $E && $P $C/probe_run.py $E $O/states_yc12br_4737029/yc12_random1_D400.pkl $O/probe_yc12u_D400_K3_$J.json probes=total,ab,abc ps=0,0.1 m=300 space=one K=3 log=100
