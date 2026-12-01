cd $D/code && $P $C/ladder_bench.py $D/code $O/ladder_bench_J03_$J.json 8 10 12 Jleg=0.3 threads=$T check=$C/bench/ladder_ed_J03.json
cd $D/code && $P $C/ladder_bench.py $D/code $O/ladder_bench_J1_$J.json 8 10 Jleg=1.0 threads=$T check=$C/bench/ladder_ed_J1.json
cd $D/code && $P $C/ladder_bench.py $D/code $O/ladder_bench_J1b_$J.json 12 Jleg=1.0 threads=$T check=$C/bench/ladder_ed_J1_12.json
cd $D/code && $P $C/ladder_bench.py $D/code $O/ladder_bench_J1c_$J.json 14 16 Jleg=1.0 threads=$T
