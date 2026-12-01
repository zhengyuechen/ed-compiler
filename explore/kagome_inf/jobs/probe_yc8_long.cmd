# longer B(t) in the YC8 two-layer space (the trusted window t ~ 24 was set by 200 Lanczos steps): ab, abc at p = 0, 500 steps, D ~ 1582 (converged background).
cd $E && $P $C/probe_run.py $E $O/states_yc8p9_4718052/yc8_D1560_cont.pkl $O/probe_yc8_D1582_two_long_$J.json probes=ab,abc ps=0 m=500 space=two slab=4 hostvec=1 tmax=80 log=100
