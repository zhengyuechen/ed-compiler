# ground-state twist response on YC8 D = 1238 (zero-flux state continued to pi/4, pi/2), e(pi/2) - e(pi/4).
cd $E && $P $C/twist_inf.py $E ${EDC_ROOT}/kagome_inf/out/states_yc8p6_4710254/yc8_D1200.pkl $O/twist_yc8_D1238_$J.json thetas=0.25,0.5 cases=0:0 tol=1e-8 maxit=1500 save=${EDC_ROOT}/twist_pi/out/states_D1238_$J skip0=1
