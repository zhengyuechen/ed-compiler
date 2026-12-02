# XDiag ground state with a chosen basis backend and matrix mode, from a cluster file of export_cluster_text.py.
# Usage: julia e2e_xdiag_opts.jl cluster.txt label backend mode      backend: auto | 1sublattice ... 5sublattice | 32bit | 64bit
#        mode: otf (operator applied on the fly) | csr (stored CSR matrix, built first)
using XDiag
lines = readlines(ARGS[1]); label = ARGS[2]; backend = ARGS[3]; mode = ARGS[4]
N = parse(Int, lines[1]); nb = parse(Int, lines[2])
bonds = [parse.(Int, split(lines[2 + i])) for i in 1:nb]
np_ = parse(Int, lines[3 + nb])
perms = [parse.(Int, split(lines[3 + nb + i])) .+ 1 for i in 1:np_]
t0 = time()
ops = OpSum()
for b in bonds
    global ops += 1.0 * Op("SdotS", [b[1] + 1, b[2] + 1])
end
block = Spinhalf(N, N ÷ 2, Representation(PermutationGroup([Permutation(p) for p in perms]), ones(length(perms))); backend = backend)
setup = time() - t0
d = Int(size(block))
tm = 0.0; nnz = -1
if mode == "csr"
    t2 = time(); A = csr_matrix(ops, block); tm = time() - t2
    nnz = length(A.data)
end
t1 = time()
r = mode == "csr" ? eigvals_lanczos(A, block) : eigvals_lanczos(ops, block)
t = time() - t1
println("{\"code\": \"xdiag\", \"model\": \"$label\", \"backend\": \"$backend\", \"mode\": \"$mode\", \"group_order\": $np_, \"threads\": $(get(ENV, "OMP_NUM_THREADS", "?")), \"dim\": $d, \"setup_seconds\": $setup, \"matrix_seconds\": $tm, \"nnz\": $nnz, \"iterations\": $(r.niterations), \"lanczos_seconds\": $t, \"seconds_per_iteration\": $(t / r.niterations), \"E0\": $(r.eigenvalues[1]), \"criterion\": \"$(r.criterion)\", \"peak_rss_gib\": $(Sys.maxrss() / 2^30)}")
