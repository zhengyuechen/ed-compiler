# ExcitationGPU._apply_split (complex momenta / complex vectors through the real grouped steps; chunked slabs) against the complex label loops, YC8 D ~ 120 and 240, one layer and merged pairs.
cd $E && $P $C/test_split_apply.py $E $O/states_yc8_4707867/yc8_D120.pkl $O/test_split_D120_$J.json ps=0.1,0,1,0.37 space=both slab=1e-4
cd $E && $P $C/test_split_apply.py $E $O/states_yc8_4707867/yc8_D240.pkl $O/test_split_D240_$J.json ps=0.1,1 space=both slab=1e-3
