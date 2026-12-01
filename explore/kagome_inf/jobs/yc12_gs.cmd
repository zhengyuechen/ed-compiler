# YC12-0 (c = 6, rings of 12 spins via big_layers) ground state with lean VUMPS, ladder 100 ... 800, one-layer K=0 p=0 triplet at 400 and 800; then the twist response e(pi/2) - e(pi/4) at 400 and 800.
cd $E && $P $C/yc_uniform_gpu.py $E $O/yc12_spec_$J.json 6 100:200:400:800 grow=spectrum rings=5 lean=1 krylov=12 tol=1e-8 etol=1e-10 ecap=1e-5 accept=5e-6 maxit=2000 exc=0:0 excD=400:800 save=$O/states_yc12_$J
cd $E && $P $C/twist_inf.py $E $O/states_yc12_$J/yc12_D400.pkl $O/twist_yc12_D400_$J.json thetas=0.25,0.5 cases=0:0 tol=1e-8 maxit=2000 skip0=1 save=$O/states_yc12tw_D400_$J
cd $E && $P $C/twist_inf.py $E $O/states_yc12_$J/yc12_D800.pkl $O/twist_yc12_D800_$J.json thetas=0.25,0.5 cases=0:0 tol=1e-8 maxit=2000 skip0=1 save=$O/states_yc12tw_D800_$J
