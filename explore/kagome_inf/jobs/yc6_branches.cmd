# odd cylinder YC6, two branches seeded by opposite ring-bond bias, grown separately; smoke test first.
cd $E && $P $C/branches.py $E $O/yc6_branches_smoke_$J.json 3 40 ladder=80 seeds=1 bias=0.05
cd $E && $P $C/branches.py $E $O/yc6_branches_$J.json 3 100 ladder=200,400,800,1200 seeds=2 bias=0.05 save=$O/states_yc6br_$J
