# block_uniform on the device (overlaps_gpu, _merge_gpu) against the host path: YC8 D ~ 120 and 503 (both paths, every merged tensor), YC12 D ~ 100 (18-spin sparse merged layers; device only, energy of the merged state; the host path took 2282 s).
cd $E && $P $C/test_ublock_gpu.py $E $O/states_yc8_4707867/yc8_D120.pkl $O/test_ublock_gpu_yc8_120_$J.json cpu=1
cd $E && $P $C/test_ublock_gpu.py $E $O/states_yc8p3_4708582/yc8_D480.pkl $O/test_ublock_gpu_yc8_503_$J.json cpu=1
cd $E && $P $C/test_ublock_gpu.py $E $O/states_yc12_4731549/yc12_D100.pkl $O/test_ublock_gpu_yc12_100_$J.json cpu=0 sparse=13
