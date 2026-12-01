cd $E && $P $C/yc_uniform_gpu.py $E $O/smoke_yc4_$J.json 2 8:16 rings=9 tol=1e-7 maxit=300 exc=0:0,1:1 excD=16 region2=16 exc2=1:1 excB=1:0:0,1:1:1,0:1:0 excBD=16 save=$O/smoke_states_$J
cd $E && $P $C/prof_gpu.py $E $O/smoke_states_$J/yc4_D16.pkl K=1 p=0.5 reps=2
cd $E && $P test_uexc_gpu.py
