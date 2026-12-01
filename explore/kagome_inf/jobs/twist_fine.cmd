# the (0,0) sector at theta = 3pi/4 has its two lowest levels 0.0012 apart, at pi 0.0044: crossing or avoided crossing.
cd $E && $P $C/twist_fine.py $E $O/states_4716975/yc8_theta0.75.pkl $O/twist_fine_075_$J.json thetas=0.775,0.8,0.825,0.85,0.875,0.9,0.95,1.0 cases=0:0,3:1 k=3 save=$O/states_fine_$J
# reverse path (4717015 stopped in its -3pi/4 step): levels on the saved -pi/2 state, to compare with +pi/2 under K -> -K
cd $E && $P $C/twist_levels.py $E $O/twist_levels_neg050_$J.json $O/states_neg_4717015/yc8_theta-0.50.pkl
cd $E && $P $C/twist_fine.py $E ${EDC_ROOT}/kagome_inf/out/states_yc8p3_4708582/yc8_D480.pkl $O/twist_fine_000_$J.json cases=0:0,3:1 k=3
cd $E && $P $C/twist_fine.py $E $O/states_4716975/yc8_theta0.25.pkl $O/twist_fine_025_$J.json cases=0:0,3:1 k=3
cd $E && $P $C/twist_fine.py $E $O/states_4716975/yc8_theta0.50.pkl $O/twist_fine_050_$J.json cases=0:0,3:1 k=3
