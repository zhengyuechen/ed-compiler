# two-layer region at theta = pi on the state continued from theta = 0 (D = 503): the two near candidates first, then the second close pair.
cd $E && $P $C/region_test.py $E $O/states_4716975/yc8_theta1.00.pkl $O/region_twist_pi_D503_$J.json cases=1:0:0,1:3:1,1:1:0,1:0:1 nev=2 maxit=900 residuals=true level_tol=1e-12 memhook=1 hostbg=1
