cd $E && $P $C/twist_levels.py $E $O/twist_levels_D503_$J.json $O/states_4716975/yc8_theta0.25.pkl $O/states_4716975/yc8_theta0.50.pkl $O/states_4716975/yc8_theta0.75.pkl
cd $E && $P $C/twist_inf.py $E ${EDC_ROOT}/kagome_inf/out/states_yc8p3_4708582/yc8_D480.pkl $O/twist_yc8_D503neg_$J.json thetas=-0.25,-0.5,-0.75,-1 tol=1e-8 maxit=1500 save=$O/states_neg_$J skip0=1
