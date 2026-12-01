# / the final state O2 of the continued orthogonal search (a test run, converged) and its exact mirror image
# (written to states/s4phys, the coordinator's own copy goes to its mirror folder) against the eleven states of szritz_128_K1_11.json
# (old pairs copied): overlaps and cut projectors.  Read-only on stored states, CPU.
mkdir -p $W/states/s4phys
$MI 11 4 $W/states/s4phys $W/states/s4track/o128_B2_4690313.npz
$P $W/code/sz_cut_ritz.py $V 11 4 none $R/szritz_128_K1_13.json prior=$W/out/s4/s4-szritz11-4697802/szritz_128_K1_11.json $ST/c128_K1_4684114_n128_K1_A_4683348_Sz1_K1_A0.npz $M/c128_K1_4684114_n128_K1_A_4683348_Sz1_K1_A0_M.npz $ST/n128_K1_C_4683696_Sz1_K1_C0.npz $ST/c128_K1_4684114_n128_K1_random_4683696_Sz1_K1_random0.npz $M/c128_K1_4684114_n128_K1_random_4683696_Sz1_K1_random0_M.npz $W/states/s4track/t128_B_4685286.npz $M/t128_B_4685286_M.npz $W/states/s4track/o128_B_4685752.npz $M/o128_B_4685752_M.npz $W/states/s4track/t128_BendR_4689401.npz $W/states/s4track/t128_BendL_4689402.npz $W/states/s4track/o128_B2_4690313.npz $W/states/s4phys/o128_B2_4690313_M.npz
