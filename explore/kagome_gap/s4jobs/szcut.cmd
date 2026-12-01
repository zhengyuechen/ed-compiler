# Physics line (read-only on stored states, CPU): distribution of the total S_z left of every bond (sz_cut.py) for the
# stored YC8 triplets and singlets at 104, 128, 80, 56 spins (D = 2400) and, as controls, the YC6 96- and 132-spin states (D = 1200).
$P $W/code/sz_cut.py $V 9 4 $R/szcut_104.json $ST/c104_K1B_4683331_yc8_104_D2400_startB_t_4680329_Sz1_K1_seed0.npz $ST/c104_K1A_4683331_yc8_104_D2400_startA_t_4680329_Sz1_K1_seed0.npz $ST/c104_K0_4683333_yc8_104_D2400_startA_t0_4681924_Sz1_K0_seed0.npz $ST/c104_S_4683332_yc8_104_D2400_startA_s_4680329_Sz0_K0_seed0.npz $ST/c104_S_4683332_yc8_104_D2400_startB_s_4680329_Sz0_K0_seed0.npz
$P $W/code/sz_cut.py $V 11 4 $R/szcut_128.json $ST/c128_K1_4684114_n128_K1_A_4683348_Sz1_K1_A0.npz $W/states/s4track/t128_B_4685286.npz $ST/n128_K1_C_4683696_Sz1_K1_C0.npz $ST/n128_K0_C_4683697_Sz1_K0_C0.npz $ST/n128_S_B_4683349_Sz0_K0_B0.npz
$P $W/code/sz_cut.py $V 7 4 $R/szcut_80.json $ST/n80_K1_B_4684717_Sz1_K1_B0.npz $ST/n80_K0_A_4684718_Sz1_K0_A0.npz $ST/n80_S_B_4684717_Sz0_K0_B0.npz
$P $W/code/sz_cut.py $V 5 4 $R/szcut_56.json $SRC/yc8_56_D2400_startA_t_4680329_Sz1_K1_seed0.npz $SRC/yc8_56_D2400_startA_t_4680329_Sz1_K0_seed0.npz $SRC/yc8_56_D2400_startA_s_4680329_Sz0_K0_seed0.npz
$P $W/code/sz_cut.py $V 11 3 $R/szcut_yc6_96.json $SRC/yc6_96_D1200_saved_4680329_Sz1_K0_seed0.npz $SRC/yc6_96_D1200_saved0_4680329_Sz0_K0_seed0.npz
$P $W/code/sz_cut.py $V 15 3 $R/szcut_yc6_132.json $SRC/yc6_132_D1200_saved_t_4680652_Sz1_K0_seed0.npz $SRC/yc6_132_D1200_saved_s_4680652_Sz0_K0_seed0.npz
