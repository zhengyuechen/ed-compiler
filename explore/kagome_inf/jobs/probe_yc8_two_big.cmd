# ab, abc at p = 0 in the YC8 two-layer space on D ~ 1476 and the converged D ~ 1582 (4731792 / 4731850: ab was complex - odd under the reflection of the merged layer basis - and ran out of memory; now the real probe -i O).
cd $E && $P $C/probe_run.py $E $O/states_yc8p8_4712279/yc8_D1440.pkl $O/probe_yc8_D1476_two0_$J.json probes=ab,abc ps=0 m=200 space=two slab=8 hostvec=1 log=50
cd $E && $P $C/probe_run.py $E $O/states_yc8p9_4718052/yc8_D1560_cont.pkl $O/probe_yc8_D1582_two0_$J.json probes=ab,abc ps=0 m=200 space=two slab=4 hostvec=1 log=50
