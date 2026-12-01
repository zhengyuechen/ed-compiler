# YC10 beyond D = 800 with lean VUMPS (width test): grow the D = 800 state to 1200 and 1600.
cd $E && $P $C/yc_uniform_gpu.py $E $O/yc10_spec_$J.json 5 1200:1600 grow=spectrum load=$O/states_yc10br_4720105/yc10_plus_D800.pkl loadD=800 lean=1 tol=1e-8 etol=1e-10 ecap=1e-5 accept=5e-6 maxit=3000 save=$O/states_yc10p_$J
cd $E && $P $C/xi_states.py $E $O/yc10_xi_$J.json $O/states_yc10p_$J/yc10_D1200.pkl $O/states_yc10p_$J/yc10_D1600.pkl sectors=0:0,1:0
