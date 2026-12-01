# probe-started spectra in the YC8 two-layer (merged pairs) excitation space, slabs in label ranges, previous vector on the host.
# (1) ab, abc at p = 0 (real) on D ~ 1476 and the converged D ~ 1582; 200 Lanczos steps.  Complex momenta do not fit there (the construction alone is 54 GB at 1582).
cd $E && $P $C/probe_run.py $E $O/states_yc8p8_4712279/yc8_D1440.pkl $O/probe_yc8_D1476_two0_$J.json probes=ab,abc ps=0 m=200 space=two slab=8 hostvec=1 log=50
cd $E && $P $C/probe_run.py $E $O/states_yc8p9_4718052/yc8_D1560_cont.pkl $O/probe_yc8_D1582_two0_$J.json probes=ab,abc ps=0 m=200 space=two slab=4 hostvec=1 log=50
# (2) the cell total spin needs p != 0: one and two layers on D ~ 839 and 1001, total at p = 0, 0.1 pi, ab and abc at the same momenta, 200 steps.
cd $E && $P $C/probe_run.py $E $O/states_yc8p4_4708764/yc8_D800.pkl $O/probe_yc8_D839_both_$J.json probes=total,ab,abc ps=0,0.1 m=200 space=both slab=8 hostvec=1 log=50
cd $E && $P $C/probe_run.py $E $O/states_yc8p5_4709791/yc8_D960.pkl $O/probe_yc8_D1001_both_$J.json probes=total,ab,abc ps=0,0.1 m=200 space=both slab=8 hostvec=1 log=50
