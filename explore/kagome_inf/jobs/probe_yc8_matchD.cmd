# YC8 at the bond dimension of the uniform YC12 point (D ~ 430 there; YC8 D ~ 503 is the nearest saved state): one-layer probes K = 0 and K = 2, 300 steps, the momenta of the YC12 runs.
cd $E && $P $C/probe_run.py $E $O/states_yc8p3_4708582/yc8_D480.pkl $O/probe_yc8_D503_one_$J.json probes=total,ab,abc ps=0,0.1 m=300 space=one check=1 log=100
cd $E && $P $C/probe_run.py $E $O/states_yc8p3_4708582/yc8_D480.pkl $O/probe_yc8_D503_K2_$J.json probes=total,ab,abc ps=0,0.1 m=300 space=one K=2 log=100
