# the device finite start found lower energies than the host engine (YC8 7 rings D = 64: -35.1667636 against -35.0853606; YC12: -52.0439731 against -52.0177628).  Better minimum or a non-variational result?  (1) YC4 3 rings at D = 256 (exact or nearly): both engines must agree.  (2) YC8 7 rings: host and device at D = 128 and 256; a device D = 64 energy below a converged larger-D energy would be non-variational.
cd $E && $P $C/test_finite_gpu.py $E $O/test_finite_gpu_yc4_256_$J.json 2 3 256 cpu=1
cd $E && $P $C/test_finite_gpu.py $E $O/test_finite_gpu_yc8_128_$J.json 4 7 128 cpu=1
cd $E && $P $C/test_finite_gpu.py $E $O/test_finite_gpu_yc8_256_$J.json 4 7 256 cpu=1
