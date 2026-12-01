cd $W/tests && $P su2v2_bench.py $W/clean 1 7 3 450 0 0 $O/hs_clean1_D450_S0K0_$J.json
cd $W/tests && SU2V2_MINCOLS=1000000000 $P su2v2_bench.py $W/patched 2 7 3 450 0 0 $O/hs_patch2hostsvd_D450_S0K0_$J.json
cd $W/tests && $P su2v2_bench.py $W/clean 1 7 3 450 2 0 $O/hs_clean1_D450_S2K0_$J.json
cd $W/tests && SU2V2_MINCOLS=1000000000 $P su2v2_bench.py $W/patched 2 7 3 450 2 0 $O/hs_patch2hostsvd_D450_S2K0_$J.json
cd $W/tests && $P su2v2_bench.py $W/clean 1 7 3 600 0 0 $O/hs_clean1_D600_S0K0_$J.json
cd $W/tests && SU2V2_MINCOLS=1000000000 $P su2v2_bench.py $W/patched 2 7 3 600 0 0 $O/hs_patch2hostsvd_D600_S0K0_$J.json
cd $W/tests && $P su2v2_bench.py $W/clean 1 7 3 600 2 0 $O/hs_clean1_D600_S2K0_$J.json
cd $W/tests && SU2V2_MINCOLS=1000000000 $P su2v2_bench.py $W/patched 2 7 3 600 2 0 $O/hs_patch2hostsvd_D600_S2K0_$J.json
