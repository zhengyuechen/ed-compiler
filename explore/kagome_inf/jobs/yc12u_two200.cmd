# YC12 two-layer probes and levels on the uniform state D ~ 220 (replaces 4736389, which ran on the modulated lineage).
cd $E && /usr/bin/time -v $P $C/probe_run.py $E $O/states_yc12br_4737029/yc12_random1_D200.pkl $O/probe_yc12u_D200_two_$J.json probes=total,ab,abc ps=0,0.1 m=200 space=both check=1 levels=1 sparse=13 slab=4 hostvec=1 log=50
