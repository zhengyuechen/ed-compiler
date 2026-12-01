# the minus branch in the other bond-charge structure (label sets centred at -1/2 on even-offset bonds, 0 on odd), same ladder as 4718824.
cd $E && $P $C/branches.py $E $O/yc6_branches_flip_$J.json 3 100 ladder=200,400,800,1200 bias=0.05 flip=1 save=$O/states_yc6flip_$J
