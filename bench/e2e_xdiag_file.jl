# Ground-state energy with XDiag from a cluster file of export_cluster_text.py (N, bonds, permutations), in the trivial
# representation of the permutation group (all characters 1), S_z = 0; eigvals_lanczos with its defaults (1e-12).
# Usage: julia e2e_xdiag_file.jl cluster.txt label
using XDiag
lines = readlines(ARGS[1]); label = ARGS[2]
N = parse(Int, lines[1]); nb = parse(Int, lines[2])
bonds = [parse.(Int, split(lines[2 + i])) for i in 1:nb]
np_ = parse(Int, lines[3 + nb])
perms = [parse.(Int, split(lines[3 + nb + i])) .+ 1 for i in 1:np_]
t0 = time()
ops = OpSum()
for b in bonds
    global ops += 1.0 * Op("SdotS", [b[1] + 1, b[2] + 1])
end
block = Spinhalf(N, N ÷ 2, Representation(PermutationGroup([Permutation(p) for p in perms]), ones(length(perms))))
setup = time() - t0
d = Int(size(block))
t1 = time()
r = eigvals_lanczos(ops, block)
t = time() - t1
println("{\"code\": \"xdiag\", \"model\": \"$label\", \"group_order\": $np_, \"threads\": $(get(ENV, "OMP_NUM_THREADS", "?")), \"dim\": $d, \"setup_seconds\": $setup, \"iterations\": $(r.niterations), \"lanczos_seconds\": $t, \"seconds_per_iteration\": $(t / r.niterations), \"E0\": $(r.eigenvalues[1]), \"criterion\": \"$(r.criterion)\", \"peak_rss_gib\": $(Sys.maxrss() / 2^30)}")
