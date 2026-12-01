# The finite-cylinder start on the device (edc_dmrg_gpu3g) against the host engine: YC8 7 rings D = 64 (both), YC12 7 rings D = 100 (device; host -52.01776279 in 4737029, ~23 min).
cd $E && $P $C/test_finite_gpu.py $E $O/test_finite_gpu_yc8_$J.json 4 7 64 cpu=1
cd $E && $P $C/test_finite_gpu.py $E $O/test_finite_gpu_yc12_$J.json 6 7 100 cpu=0 E_ref=-52.01776279
