# ("run what you want, the cluster is free"; choices): exact mirror images of the two end-lengthened
# starts and of the states the end-lengthened runs reached (sweep 30 and final), written to states/s4phys.  CPU.
mkdir -p $W/states/s4phys
$MI 11 4 $W/states/s4phys $W/states/s4len/len128_c104_K1B_endR.npz
$MI 11 4 $W/states/s4phys $W/states/s4len/len128_c104_K1B_endL.npz
$MI 11 4 $W/states/s4phys $W/states/s4track/t128_BendR_4689401.npz
$MI 11 4 $W/states/s4phys $W/states/s4track/t128_BendL_4689402.npz
$MI 11 4 $W/states/s4phys $W/states/s4track/t128_BendR2_4697350.npz
$MI 11 4 $W/states/s4phys $W/states/s4track/t128_BendL2_4697351.npz
