# A: D = 839, theta = pi (branch from theta = 0, a test run states): layer shares of the one-layer levels, then two-layer for the two candidates.
cd $E && $P $C/twist_fine.py $E $O/states_D839_4717156/yc8_theta1.00.pkl $O/twist_fine_D839pi_$J.json cases=0:0,3:1 k=3
cd $E && $P $C/region_test.py $E $O/states_D839_4717156/yc8_theta1.00.pkl $O/region_twist_pi_D839_$J.json cases=1:0:0,1:3:1 nev=2 maxit=900 residuals=true level_tol=1e-12 memhook=1 hostbg=1
