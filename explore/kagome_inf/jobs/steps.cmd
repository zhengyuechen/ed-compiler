cd $E && $P test_uexc_gpu.py
cd $E && $P test_ublock.py
cd $E && $P $C/prof_gpu.py $E $O/states_yc8p_4708127/yc8_D360.pkl K=0 p=0 reps=2
cd $E && $P $C/prof_gpu.py $E $O/states_yc8p5_4709791/yc8_D960.pkl K=0 p=0 reps=2
cd $E && $P $C/cmp_solvers.py $E $O/states_yc8s_4708051/yc8_D240.pkl merged=0 cases=1:0:0,0:2:1
