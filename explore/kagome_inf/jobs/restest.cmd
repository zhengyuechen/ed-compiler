cd $E && $P test_uexc_gpu.py
cd $E && $P $C/region_test.py $E $O/states_yc8s_4708051/yc8_D240.pkl $O/region_res_D240_$J.json cases=1:0:0,0:2:1 nev=2 maxit=900 residuals=true
