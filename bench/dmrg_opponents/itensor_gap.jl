# ITensorMPS.jl on one GPU as an opponent for the gap of the DMRG benchmark problem: lowest singlet and lowest
# triplet in ONE process, so that Julia's compilation is paid once.  Dense tensors without symmetry, as in the tuned
# singlet runs of (the block-sparse form was 14 times slower per sweep on this GPU).
#   julia itensor_gap.jl bonds_60.txt <maxdim> <gpu|cpu> [nsweeps] [singlet|triplet|both]
# Without a conserved S_z the lowest state of H is the singlet.  The triplet is the lowest state of
#   H' = H + lambda (S_z^total - 1)^2        (lambda = ITN_LAMBDA, default 1)
# which commutes with S_z^total; its lowest level is the lowest S_z = 1 level of H as long as lambda exceeds the gap, and
# <H'> is an upper bound for it.  ITN_TINIT=product starts the triplet from a product state with S_z = 1 (default: random MPS).  At the end <H> and <(S_z - 1)^2> = (<H'> - <H>) / lambda are printed.
# Schedule from ITN_DIMS / ITN_NOISE (comma lists, the last value repeats), ITN_CUTOFF, ITN_KRYLOV, ITN_MAXITER, as in
# bench/dmrg_gpu/itensor_kagome.jl.  Clocks: "state" from the first sweep of that state, "process" from the first line
# after the packages are loaded (MPO construction and compilation included).
using ITensors, ITensorMPS, LinearAlgebra, Printf, Random
const T00 = time()
file = ARGS[1]; maxD = parse(Int, ARGS[2]); gpu = ARGS[3] == "gpu"
nsw = length(ARGS) > 3 ? parse(Int, ARGS[4]) : 12; which = length(ARGS) > 4 ? ARGS[5] : "both"
if gpu
    using CUDA
end
lam = parse(Float64, get(ENV, "ITN_LAMBDA", "1.0")); Random.seed!(parse(Int, get(ENV, "ITN_SEED", "1")))

function hamiltonian(lines, sites; lam=0.0, target=0.0)
    N = length(sites); os = OpSum()
    for l in lines[2:end]
        f = split(l); length(f) < 3 && continue
        i = parse(Int, f[1]) + 1; j = parse(Int, f[2]) + 1; J = parse(Float64, f[3])
        os += J, "Sz", i, "Sz", j; os += J/2, "S+", i, "S-", j; os += J/2, "S-", i, "S+", j
    end
    if lam != 0                                       # lam (S_z - m)^2 = lam [ N/4 + 2 sum_{i<j} Sz_i Sz_j - 2 m sum_i Sz_i + m^2 ]
        for i in 1:N, j in (i+1):N
            os += 2lam, "Sz", i, "Sz", j
        end
        for i in 1:N
            os += -2lam*target, "Sz", i; os += lam*(0.25 + target^2/N), "Id", i
        end
    end
    return MPO(os, sites)
end

function sweeps(H, psi, label, dims, noise, cutoff, krylov, maxiter, gpu)
    t0 = time(); energy = 0.0
    for sw in 1:length(dims)
        ts = time()
        energy, psi = dmrg(H, psi; nsweeps=1, maxdim=dims[sw], cutoff=cutoff, noise=noise[sw], eigsolve_krylovdim=krylov, eigsolve_maxiter=maxiter, outputlevel=0)
        gpu && CUDA.synchronize()
        @printf("  %s sweep %2d D=%5d: E = %.10f | %8.2f s (state %9.2f, process %9.2f) | largest bond %d\n", label, sw, dims[sw], energy, time() - ts, time() - t0, time() - T00, maxlinkdim(psi)); flush(stdout)
    end
    return energy, psi
end

lines = readlines(file); N = parse(Int, lines[1]); sites = siteinds("S=1/2", N)
envlist(name, default) = haskey(ENV, name) ? [parse(Float64, x) for x in split(ENV[name], ",")] : default
pad(v, n) = [v[min(i, length(v))] for i in 1:n]
dims = min.(Int.(pad(envlist("ITN_DIMS", [100.0, 200.0, 400.0, 800.0, Float64(maxD)]), nsw)), maxD)
noise = pad(envlist("ITN_NOISE", [1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10, 0.0]), nsw)
cutoff = parse(Float64, get(ENV, "ITN_CUTOFF", "1e-10")); krylov = parse(Int, get(ENV, "ITN_KRYLOV", "6")); maxiter = parse(Int, get(ENV, "ITN_MAXITER", "2"))
dev(x) = gpu ? NDTensors.cu(x) : x
@printf("ITensorMPS: N = %d, maxdim = %d, dense (no symmetry), Float64, %s, lambda = %g\n", N, maxD, gpu ? "GPU" : "CPU", lam)
@printf("schedule: dims %s | noise %s | cutoff %g | eigsolve_krylovdim %d | eigsolve_maxiter %d\n", string(dims), string(noise), cutoff, krylov, maxiter)
H0 = hamiltonian(lines, sites); Es = NaN; Et = NaN
if which in ("singlet", "both")
    H = dev(H0); psi = dev(random_mps(sites; linkdims=20))
    @printf("singlet: MPO bond dimension %d, storage %s, process clock %.2f s at the first sweep\n", maxlinkdim(H0), string(typeof(ITensors.data(psi[div(N, 2)]))), time() - T00)
    Es, psi = sweeps(H, psi, "singlet", dims, noise, cutoff, krylov, maxiter, gpu)
    psi = nothing; H = nothing; GC.gc()
    gpu && CUDA.reclaim()
end
if which in ("triplet", "both")
    H1 = hamiltonian(lines, sites; lam=lam, target=1.0); H = dev(H1)
    if get(ENV, "ITN_TINIT", "random") == "product"           # product state with S_z = 1 (Neel, one down spin turned up): H' conserves S_z,
        st = [isodd(n) ? "Up" : "Dn" for n in 1:N]; st[2] = "Up" # so the state stays in S_z = 1 and the penalty only guards round-off
        psi = dev(MPS(sites, st))
    else
        psi = dev(random_mps(sites; linkdims=20))
    end
    @printf("triplet: MPO bond dimension %d (H + lambda (S_z - 1)^2), process clock %.2f s at the first sweep\n", maxlinkdim(H1), time() - T00)
    Et, psi = sweeps(H, psi, "triplet", dims, noise, cutoff, krylov, maxiter, gpu)
    EH = real(inner(psi', dev(H0), psi)) / real(inner(psi, psi))
    @printf("triplet: <H'> = %.10f, <H> = %.10f, <(S_z - 1)^2> = %.3e\n", Et, EH, (Et - EH) / lam)
end
@printf("summary: singlet %.10f triplet %.10f gap %.10f | process %.1f s\n", Es, Et, Et - Es, time() - T00)
