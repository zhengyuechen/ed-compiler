cd $E && $P test_umps_gpu.py
cd $E && $P test_uexc_gpu.py
cd $E && $P test_ublock.py
cd $E && $P test_uexpand.py
cd $E && $P $C/prof_gpu.py $E $O/states_yc8p_4708127/yc8_D360.pkl K=0 p=0 reps=3
cd $E && $P $C/cmp_solvers.py $E $O/states_yc8s_4708051/yc8_D240.pkl merged=0 cases=1:0:0,0:2:1
cd $E && $P $C/cmp_solvers.py $E $O/states_yc8p_4708127/yc8_D360.pkl merged=1 cases=1:0:0
