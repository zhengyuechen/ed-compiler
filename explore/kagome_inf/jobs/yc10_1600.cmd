# YC10 continued: xi of the converged D ~ 1300 state (lean), then D = 1600 with lean VUMPS and 12 Lanczos vectors per layer (40 needed 30 GB), then its xi.
cd $E && $P $C/xi_states.py $E $O/yc10_xi_$J.json $O/states_yc10p_4722033/yc10_D1200.pkl sectors=0:0,1:0 lean=1
cd $E && $P $C/yc_uniform_gpu.py $E $O/yc10_spec2_$J.json 5 1600 grow=spectrum load=$O/states_yc10p_4722033/yc10_D1200.pkl loadD=1200 lean=1 krylov=12 tol=1e-8 etol=1e-10 ecap=1e-5 accept=5e-6 maxit=3000 save=$O/states_yc10p2_$J
cd $E && $P $C/xi_states.py $E $O/yc10_xi2_$J.json $O/states_yc10p2_$J/yc10_D1600.pkl sectors=0:0,1:0 lean=1
