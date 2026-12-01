# (option A): the 104-spin K = 1 candidate B at D = 2400 written on 128 spins with the two new
# rings at an end (lengthen.py cut=0: left end, cut=17: right end; the 104-spin state is not cut).  CPU.
mkdir -p $W/states/s4len
$P $W/code/lengthen.py $V $ST/c104_K1B_4683331_yc8_104_D2400_startB_t_4680329_Sz1_K1_seed0.npz 9 4 $W/states/s4len/len128_c104_K1B_endL.npz cut=0 > $R/len128_c104_K1B_endL.json
$P $W/code/lengthen.py $V $ST/c104_K1B_4683331_yc8_104_D2400_startB_t_4680329_Sz1_K1_seed0.npz 9 4 $W/states/s4len/len128_c104_K1B_endR.npz cut=17 > $R/len128_c104_K1B_endR.json
