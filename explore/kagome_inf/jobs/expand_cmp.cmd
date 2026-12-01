cd $E && $P $C/yc_uniform_gpu.py $E $O/expcmp_opt_$J.json 4 240 grow=optimal load=$O/states_yc8_4707867/yc8_D120.pkl loadD=120 tol=1e-8 etol=1e-10 ecap=1e-5 accept=5e-6 maxit=1500 excD=0
cd $E && $P $C/yc_uniform_gpu.py $E $O/expcmp_spec_$J.json 4 240 grow=spectrum load=$O/states_yc8_4707867/yc8_D120.pkl loadD=120 tol=1e-8 etol=1e-10 ecap=1e-5 accept=5e-6 maxit=1500 excD=0
