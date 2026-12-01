# probe-started spectra, YC8 one-layer excitation space, D ~ 1476 and the converged D ~ 1582; total at p = 0 (spin-rotation breaking), 0.1, 0.2 pi; ab, abc at 0, 0.1, 0.2 pi; 300 Lanczos steps.
cd $E && $P $C/probe_run.py $E $O/states_yc8_4707867/yc8_D120.pkl $O/probe_smoke_D120_$J.json probes=total,ab ps=0,0.1 m=30 space=both check=1 hostvec=1 log=0
cd $E && $P $C/probe_run.py $E $O/states_yc8p8_4712279/yc8_D1440.pkl $O/probe_yc8_D1476_one_$J.json probes=total,ab,abc ps=0,0.1,0.2 m=300 space=one log=100
cd $E && $P $C/probe_run.py $E $O/states_yc8p9_4718052/yc8_D1560_cont.pkl $O/probe_yc8_D1582_one_$J.json probes=total,ab,abc ps=0,0.1,0.2 m=300 space=one log=100
