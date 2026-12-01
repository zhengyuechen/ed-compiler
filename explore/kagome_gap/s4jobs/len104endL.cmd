# the left-end version again (a test run wrote the right-end state; its left-end line stopped in save_state because
# the engine finds the centre on layer 0 there; lengthen.py now installs the state at that centre).  CPU.
$P $W/code/lengthen.py $V $ST/c104_K1B_4683331_yc8_104_D2400_startB_t_4680329_Sz1_K1_seed0.npz 9 4 $W/states/s4len/len128_c104_K1B_endL.npz cut=0 > $R/len128_c104_K1B_endL.json
