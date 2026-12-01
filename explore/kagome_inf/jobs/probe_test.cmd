# probe-started spectra (edc_uprobe, probe_run.py) with the ground-state checks (|y|^2 vs the correlation sum, first moment vs the double commutator, lowest pole vs the lowest level) on YC8 D ~ 120 and 240, one- and two-layer, p = 0, 0.1 pi, 0.2 pi (complex momenta in the two-layer space).
cd $E && $P $C/probe_run.py $E $O/states_yc8_4707867/yc8_D120.pkl $O/probe_yc8_D120_$J.json probes=total,ab,abc ps=0,0.1,0.2 m=120 space=both check=1 levels=1 log=0
cd $E && $P $C/probe_run.py $E $O/states_yc8_4707867/yc8_D240.pkl $O/probe_yc8_D240_$J.json probes=total,ab,abc ps=0,0.1 m=150 space=both check=1 levels=1 log=0
# sparse layers: the YC6 tail lattice again (lowest of three seeds at D = 64 and 128), then the YC8 D = 503 two-layer level with sparse merged layers (failed on the old excitation code)
cd $E && $P $C/test_sparse_layers.py $E $O/test_sparse_yc6_D64_$J.json D=64 seeds=0,1,2 only=YC6
cd $E && $P $C/test_sparse_layers.py $E $O/test_sparse_yc6_D128_$J.json D=128 seeds=0,1,2 only=YC6
cd $E && $P $C/region_test.py $E $O/states_yc8p3_4708582/yc8_D480.pkl $O/region_sparse_D503_$J.json cases=1:0:0 nev=2 maxit=900 residuals=true level_tol=1e-12 hostbg=1 sparse=12
# YC12: one-layer levels K = 0, 3 (q_perp = 0, pi) at p = 0, 0.1 pi on D ~ 200; two-layer levels with 18-spin sparse merged layers on D ~ 100; probes on D ~ 100 (one- and two-layer)
cd $E && $P $C/levels.py $E $O/states_yc12_4731549/yc12_D200.pkl $O/levels_yc12_D200_$J.json cases=1:0:0,1:3:0,1:0:0.1,1:3:0.1 nev=2 tol=1e-7
cd $E && $P $C/region_test.py $E $O/states_yc12_4731549/yc12_D100.pkl $O/region_yc12_D100_$J.json cases=1:0:0,1:3:0 nev=2 maxit=900 residuals=true level_tol=1e-12 hostbg=1 sparse=13
cd $E && $P $C/probe_run.py $E $O/states_yc12_4731549/yc12_D100.pkl $O/probe_yc12_D100_$J.json probes=total,ab,abc ps=0,0.1 m=120 space=both check=1 levels=1 sparse=13 log=0
