# width dependence of the odd-cylinder dimerisation, YC10 (c = 5), plus branch only, ladder to 800 (memory).
cd $E && $P $C/branches.py $E $O/yc10_branches_$J.json 5 100 ladder=200,400,800 seeds=1 bias=0.05 only=plus save=$O/states_yc10br_$J
