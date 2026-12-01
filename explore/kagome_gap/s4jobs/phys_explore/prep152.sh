# (check 1: where does the excitation of F sit at 152 spins): the free two-sided 128-spin state F
# (p128_Ffree_4704578) and its exact mirror image, each written on 152 spins with the two new rings at the left end (cut=0) and at
# the right end (cut=21): no bond of F is cut.  Run as ONE line of a command file.
F=$W/states/s4phys/p128_Ffree_4704578.npz; G=$W/states/s4phys
$MI 11 4 $G $F; echo "mirror exit $?"
for src in p128_Ffree_4704578 p128_Ffree_4704578_M; do for c in 0 21; do
  tag=$([ $src = p128_Ffree_4704578 ] && echo F || echo Fm)_$([ $c = 0 ] && echo endL || echo endR)
  $P $W/code/lengthen.py $V $G/$src.npz 11 4 $G/len152_${tag}.npz cut=$c > $R/len152_${tag}.json; echo "$tag exit $? | $(date)"
done; done
