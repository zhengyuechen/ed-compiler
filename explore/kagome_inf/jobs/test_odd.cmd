# odd-layer support in the uniform GPU engine; tests (chain as one-spin layers vs Bethe, YC8 regression, YC6 infinite vs finite).
cd $E && $P $C/test_odd_layers.py $E $O/test_odd_layers_$J.json yc8=$O/states_yc8p3_4708582/yc8_D480.pkl
