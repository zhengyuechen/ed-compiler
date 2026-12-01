cd $E && $P test_uexc_gpu.py
cd $E && $P $C/mem_uexc.py $E $O/states_yc8s_4708051/yc8_D240.pkl merged=1
cd $E && $P $C/region_test.py $E $O/states_yc8p4_4708764/yc8_D640.pkl $O/region_yc8_D640_$J.json cases=1:0:0,0:2:1 nev=2 maxit=900
