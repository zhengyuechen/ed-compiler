# umps.Cell builds its dense blocks only on use (4731851 / 4732801: the YC12 merged cell grew past 250 GB building them; the GPU code never reads them).
# (0) regression on YC8 D ~ 120 (lazy cell: double commutator and correlation sum as before: S(0.1 pi) 0.1072610919, F_dc 0.1137526210)
cd $E && $P $C/probe_run.py $E $O/states_yc8_4707867/yc8_D120.pkl $O/probe_lazy_D120_$J.json probes=total ps=0.1 m=20 space=both check=1 log=0
# (1) the YC12 construction profile, (2) YC12 D ~ 100 two-layer levels K = 0, 3, (3) YC12 probes one and two layers
cd $E && /usr/bin/time -v $P $C/yc12_merge_profile.py $E $O/states_yc12_4731549/yc12_D100.pkl
cd $E && /usr/bin/time -v $P $C/region_test.py $E $O/states_yc12_4731549/yc12_D100.pkl $O/region_yc12_D100_$J.json cases=1:0:0,1:3:0 nev=2 maxit=900 residuals=true level_tol=1e-12 hostbg=1 sparse=13
cd $E && /usr/bin/time -v $P $C/probe_run.py $E $O/states_yc12_4731549/yc12_D100.pkl $O/probe_yc12_D100_$J.json probes=total,ab,abc ps=0,0.1 m=120 space=both check=1 levels=1 sparse=13 log=0
