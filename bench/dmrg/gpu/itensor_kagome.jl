# External baseline of the DMRG GPU benchmark: ITensorMPS.jl (two-site DMRG on a snake through the bond list) on one GPU.
#   julia itensor_kagome.jl bonds_60.txt <maxdim> <qn|dense> <gpu|cpu> [2*S_z] [nsweeps]
# bonds file: first line N, then "i j J" (sites from 0).  Prints one line per sweep (energy, seconds, largest bond) and
# what was actually used: symmetry (S_z blocks or none), element type, device.
using ITensors, ITensorMPS, LinearAlgebra, Printf
file = ARGS[1]; maxD = parse(Int, ARGS[2]); qn = ARGS[3] == "qn"; gpu = ARGS[4] == "gpu"
tsz = length(ARGS) > 4 ? parse(Int, ARGS[5]) : 0; nsw = length(ARGS) > 5 ? parse(Int, ARGS[6]) : 12
if gpu
    using CUDA
end
lines = readlines(file); N = parse(Int, lines[1]); sites = siteinds("S=1/2", N; conserve_qns=qn); os = OpSum()
for l in lines[2:end]
    f = split(l); i = parse(Int, f[1]) + 1; j = parse(Int, f[2]) + 1; J = parse(Float64, f[3])
    global os += J, "Sz", i, "Sz", j; global os += J/2, "S+", i, "S-", j; global os += J/2, "S-", i, "S+", j
end
H = MPO(os, sites)
state = [isodd(n) ? "Up" : "Dn" for n in 1:N]
for n in 2:2:tsz                                    # 2 S_z = tsz: turn tsz/2 down spins up
    state[n] = "Up"
end
psi = random_mps(sites, state; linkdims=20)
if gpu
    H = NDTensors.cu(H); psi = NDTensors.cu(psi)
end
@printf("ITensorMPS: N = %d, 2 S_z = %d, maxdim = %d, symmetry = %s, element type = %s, storage = %s, MPO bond dimension = %d\n",
        N, tsz, maxD, qn ? "U(1) S_z (block sparse)" : "none (dense)", string(eltype(psi[1])), string(typeof(ITensors.data(psi[div(N, 2)]))), maxlinkdim(H))
# schedule: defaults = round 1 (untuned); for tuning, ITN_DIMS / ITN_NOISE (comma lists, the last value repeats),
# ITN_CUTOFF, ITN_KRYLOV (eigsolve_krylovdim), ITN_MAXITER (eigsolve_maxiter)
envlist(name, default) = haskey(ENV, name) ? [parse(Float64, x) for x in split(ENV[name], ",")] : default
pad(v, n) = [v[min(i, length(v))] for i in 1:n]
dims = Int.(pad(envlist("ITN_DIMS", vcat(fill(min(maxD, 100), 2), fill(min(maxD, 400), 2), fill(maxD, nsw - 4))), nsw)); dims = min.(dims, maxD)
noise = pad(envlist("ITN_NOISE", vcat(fill(1e-4, 4), fill(1e-5, 4), fill(0.0, nsw - 8))), nsw)
cutoff = parse(Float64, get(ENV, "ITN_CUTOFF", "1e-12")); krylov = parse(Int, get(ENV, "ITN_KRYLOV", "3")); maxiter = parse(Int, get(ENV, "ITN_MAXITER", "1"))
@printf("schedule: dims %s | noise %s | cutoff %g | eigsolve_krylovdim %d | eigsolve_maxiter %d\n", string(dims), string(noise), cutoff, krylov, maxiter)
t0 = time(); energy = 0.0
for sw in 1:nsw
    ts = time()
    global energy, psi = dmrg(H, psi; nsweeps=1, maxdim=dims[sw], cutoff=cutoff, noise=noise[sw], eigsolve_krylovdim=krylov, eigsolve_maxiter=maxiter, outputlevel=0)
    gpu && CUDA.synchronize()
    @printf("  sweep %2d D=%5d: E = %.10f | %8.2f s (elapsed %9.2f) | largest bond %d\n", sw, dims[sw], energy, time() - ts, time() - t0, maxlinkdim(psi)); flush(stdout)
end
@printf("summary: E = %.10f total %.1f s\n", energy, time() - t0)
