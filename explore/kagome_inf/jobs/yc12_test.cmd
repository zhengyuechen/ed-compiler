# YC12 tests again (levels.py built the model before big_layers; the two-layer region was killed at the 64 GB host limit).  Host 240 GB, peak host memory recorded (time -v).
cd $E && $P $C/levels.py $E $O/states_yc12_4731549/yc12_D200.pkl $O/levels_yc12_D200_$J.json cases=1:0:0,1:3:0,1:0:0.1,1:3:0.1 nev=2 tol=1e-7
cd $E && /usr/bin/time -v $P $C/region_test.py $E $O/states_yc12_4731549/yc12_D100.pkl $O/region_yc12_D100_$J.json cases=1:0:0,1:3:0 nev=2 maxit=900 residuals=true level_tol=1e-12 hostbg=1 sparse=13
cd $E && /usr/bin/time -v $P $C/probe_run.py $E $O/states_yc12_4731549/yc12_D100.pkl $O/probe_yc12_D100_$J.json probes=total,ab,abc ps=0,0.1 m=120 space=both check=1 levels=1 sparse=13 log=0
