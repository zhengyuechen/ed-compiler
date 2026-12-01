# the mirror images that a test run did not write (its wrapper lost the command file after the second line: Stale file
# handle).  Run as ONE line of a command file, so that a replaced command file cannot stop it half way.
for f in $W/states/s4len/len128_c104_K1B_endL.npz $W/states/s4track/t128_BendR_4689401.npz $W/states/s4track/t128_BendL_4689402.npz $W/states/s4track/t128_BendR2_4697350.npz $W/states/s4track/t128_BendL2_4697351.npz; do
  echo "-- $f"; $MI 11 4 $W/states/s4phys $f; echo "exit $? | $(date)"
done
