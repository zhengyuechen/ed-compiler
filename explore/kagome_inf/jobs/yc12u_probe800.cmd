# on the uniform YC12 state D ~ 860: one-layer probes K = 0 and K = 3 (q_perp = pi), p = 0, 0.1 pi, 300 steps.
cd $E && $P $C/probe_run.py $E $O/states_yc12u_4738679/yc12_D800.pkl $O/probe_yc12u_D800_$J.json probes=total,ab,abc ps=0,0.1 m=300 space=one log=100
cd $E && $P $C/probe_run.py $E $O/states_yc12u_4738679/yc12_D800.pkl $O/probe_yc12u_D800_K3_$J.json probes=total,ab,abc ps=0,0.1 m=300 space=one K=3 log=100
