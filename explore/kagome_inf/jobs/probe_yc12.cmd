# items 1-2: YC12 half of the B(t) figure and q_perp = pi.  Probe operator blocks sparse, host checks from the one-layer cell (4733692 ran out of host memory with dense 18-spin blocks).
# (0) transverse momentum test: YC8 D ~ 120, K = 2 (q_perp = pi), one and two layers, correlation-sum check with the transverse phases
cd $E && $P $C/probe_run.py $E $O/states_yc8_4707867/yc8_D120.pkl $O/probe_yc8_D120_K2_$J.json probes=total,ab,abc ps=0,0.1 m=60 space=both check=1 K=2 log=0
# (1) YC12 D ~ 100, one and two layers again (feature test)
cd $E && /usr/bin/time -v $P $C/probe_run.py $E $O/states_yc12_4731549/yc12_D100.pkl $O/probe_yc12_D100_$J.json probes=total,ab,abc ps=0,0.1 m=120 space=both check=1 sparse=13 log=0
# (2) YC12 one layer at D = 400 and 800, K = 0 and K = 3, the momenta of the YC8 runs
cd $E && $P $C/probe_run.py $E $O/states_yc12_4731549/yc12_D400.pkl $O/probe_yc12_D400_one_$J.json probes=total,ab,abc ps=0,0.1 m=300 space=one check=1 log=100
cd $E && $P $C/probe_run.py $E $O/states_yc12_4731549/yc12_D800.pkl $O/probe_yc12_D800_one_$J.json probes=total,ab,abc ps=0,0.1 m=300 space=one log=100
cd $E && $P $C/probe_run.py $E $O/states_yc12_4731549/yc12_D400.pkl $O/probe_yc12_D400_K3_$J.json probes=total,ab,abc ps=0,0.1 m=300 space=one K=3 log=100
cd $E && $P $C/probe_run.py $E $O/states_yc12_4731549/yc12_D800.pkl $O/probe_yc12_D800_K3_$J.json probes=total,ab,abc ps=0,0.1 m=300 space=one K=3 log=100
# (3) YC8 one layer, K = 2 (q_perp = pi, the partner of YC12 K = 3) on the converged D ~ 1582
cd $E && $P $C/probe_run.py $E $O/states_yc8p9_4718052/yc8_D1560_cont.pkl $O/probe_yc8_D1582_K2_$J.json probes=total,ab,abc ps=0,0.1 m=300 space=one K=2 log=100
