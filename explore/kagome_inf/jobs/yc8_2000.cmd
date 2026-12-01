# YC8 to D ~ 2000 with lean VUMPS (batched=False, old stage released), one-layer triplet K=0 p=0, then correlation lengths.
cd $E && $P $C/yc_uniform_gpu.py $E $O/yc8_spec10_$J.json 4 2000 grow=spectrum load=$O/states_yc8p9_4718052/yc8_D1560_cont.pkl loadD=1560 lean=1 tol=1e-8 etol=1e-10 ecap=1e-5 accept=5e-6 maxit=3000 exc=0:0 excD=2000 save=$O/states_yc8p10_$J
cd $E && $P $C/xi_states.py $E $O/yc8_xi7_$J.json $O/states_yc8p10_$J/yc8_D2000.pkl sectors=0:0,1:0,0:2
