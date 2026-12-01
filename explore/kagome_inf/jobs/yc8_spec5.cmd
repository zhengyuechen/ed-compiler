cd $E && $P test_uexpand.py
cd $E && $P $C/yc_uniform_gpu.py $E $O/yc8_spec5_$J.json 4 960 grow=optimal load=$O/states_yc8p4_4708764/yc8_D800.pkl loadD=800 tol=1e-8 etol=1e-10 ecap=1e-5 accept=5e-6 maxit=1500 exc=0:0,0:1,1:0,2:0 exc0=2:1 excD=960 save=$O/states_yc8p5_$J
