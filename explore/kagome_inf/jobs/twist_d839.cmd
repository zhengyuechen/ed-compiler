# Night 11-26: does the theta = pi triplet drop with D faster than at zero flux?  The D = 839 zero-flux state continued
# 0 -> pi on the same path as D = 503 (branch from theta = 0), levels at pi for the two candidates and their pi-partners (1 - K).
cd $E && $P $C/twist_inf.py $E ${EDC_ROOT}/kagome_inf/out/states_yc8p4_4708764/yc8_D800.pkl $O/twist_yc8_D839_$J.json thetas=0.25,0.5,0.75,0.9,1 cases=0:0,3:1,1:0,2:1 tol=1e-8 maxit=1500 save=$O/states_D839_$J skip0=1
