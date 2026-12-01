cd $E && $P $C/yc_uniform_gpu.py $E $O/yc8_spec7_$J.json 4 1440 grow=spectrum load=$O/states_yc8p6_4710254/yc8_D1200.pkl loadD=1200 tol=1e-8 etol=1e-10 ecap=1e-5 accept=5e-6 maxit=1500 exc=0:0,0:1,1:0,2:0 exc0=2:1 excD=1440 save=$O/states_yc8p7_$J
cd $E && $P $C/xi_states.py $E $O/yc8_xi5_$J.json $O/states_yc8p6_4710254/yc8_D1200.pkl sectors=0:0,1:0,0:2
