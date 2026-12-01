cd $E && $P test_uexc_gpu.py
cd $E && $P test_ublock.py
cd $E && $P $C/region_test.py $E $O/states_yc8s_4708051/yc8_D240.pkl $O/region_lean_D240_$J.json cases=1:0:0 nev=2
cd $E && $P $C/region_test.py $E $O/states_yc8p3_4708582/yc8_D480.pkl $O/region_yc8_D480_$J.json cases=1:0:0,0:2:1,1:0:1,1:1:0 nev=2
