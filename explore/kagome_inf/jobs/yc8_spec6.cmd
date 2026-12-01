cd $E && $P $C/xi_states.py $E $O/yc8_xi4_$J.json $O/states_yc8p5_4709791/yc8_D960.pkl sectors=0:0,1:0,0:2
cd $E && $P $C/yc_uniform_gpu.py $E $O/yc8_spec6_$J.json 4 1200:1440 grow=optimal load=$O/states_yc8p5_4709791/yc8_D960.pkl loadD=960 tol=1e-8 etol=1e-10 ecap=1e-5 accept=5e-6 maxit=1500 exc=0:0,0:1,1:0,2:0 exc0=2:1 excD=1200:1440 save=$O/states_yc8p6_$J
