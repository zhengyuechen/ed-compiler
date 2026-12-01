# Benchmarks against other packages

Every comparison uses one problem: the same Hamiltonian, the same symmetry sector and the same ground-state energy.
Both codes ran on the same machine, unless a section says otherwise.

Times are wall-clock seconds. They were measured from 21 to 28 November 2026.

Machines:
- **CPU node:** a 64-core Intel Xeon Gold 6548Y+ node.
- **GPU:** an NVIDIA H100 80 GB.
- **Laptop:** an Apple M2 Pro.

## Exact diagonalization: XDiag 0.6, same CPU node

The work is one Lanczos step in the same symmetry block, with 64 threads for both codes.

| Cluster | Block | XDiag | ed-compiler | Ratio |
|---|---|---|---|---|
| Heisenberg chain, 36 sites | k = 0 | 5.434 s | 0.635 s | 8.6× |
| square 6 × 6 | k = 0 | 15.21 s | 1.567 s | 9.7× |
| triangular 36 | Γ, all symmetries | 2.81 s | 0.115 s | 24× |
| kagome 36 | Γ, all symmetries | 4.18 s | 0.291 s | 14× |

- **Basis setup**, for the triangular and kagome clusters: XDiag 652 s and 258 s, ed-compiler 2.6 s and 3.9 s.
- **Scripts:** [`bench/e2e_xdiag.jl`](../bench/e2e_xdiag.jl), [`bench/spinsym_xdiag.jl`](../bench/spinsym_xdiag.jl) and [`bench/e2e_edc.py`](../bench/e2e_edc.py).
- **Records:** [`bench/data/first-night`](../bench/data/first-night).

## Exact diagonalization and DMRG: SciPy and TeNPy, same CPU node

The model is the 24-spin kagome YC6 cylinder at S_z = 0.

| Code | Work | Threads | Their time | ed-compiler | Ratio |
|---|---|---|---|---|---|
| SciPy (CSR matrix + `eigsh`) | ground state (579 products vs 112) | 1 | 75.7 s | 5.8 s | 13× |
| TeNPy, two-site DMRG χ = 1200 | energy to 10⁻⁸ (ours: D = 600) | 8 | 95.9 s | 4.6 s | 21× |

Per product, the times are 58.7 ms for SciPy and 42.5 ms for ed-compiler. The scripts are in [`bench/summer_compare`](../bench/summer_compare).

## DMRG: ITensorMPS.jl with CUDA, same H100

The model is the 60-spin kagome YC6 cylinder at S_z = 0 and D = 2400.

| Code | Time | Energy |
|---|---|---|
| ITensorMPS.jl, dense tensors, CUDA, retuned sweep schedule | 646.2 s | −26.6445034634 |
| ed-compiler, layer DMRG on the GPU (`dmrg-move`) | 56.6 s | −26.64454775 |

ed-compiler is 11.4× faster and reaches the lower energy. The scripts are [`bench/dmrg_gpu/itensor_kagome.jl`](../bench/dmrg_gpu/itensor_kagome.jl) and
[`bench/dmrg_gpu/bench60.py`](../bench/dmrg_gpu/bench60.py).

## Finite-temperature Lanczos: GPU code of Ghassemi Tabrizi & Kühne, same H100

The problem is the benchmark of arXiv:2607.17429: the kagome 36 cluster (2,2),(−2,4) at M = 0, with 30 symmetry blocks,
R = 8 random vectors and 60 Lanczos steps.

| Code | Time |
|---|---|
| their program (MATLAB/CUDA) | 1616.21 s |
| ed-compiler, products computed on the fly | 508 s |
| ed-compiler, stored tables | 236 s |

Their paper reports 1013 s (FP32) and 665 s (FP16) on a B200. The script is [`bench/ftlm.py`](../bench/ftlm.py).

## DMRG: block2 with SU(2), CPU

The model is the 60-spin kagome YC6 cylinder in the singlet sector. The time is measured until the energy error is
below 10⁻⁴ J. Both codes use SU(2) multiplets.
- **ed-compiler:** (j, k) layer DMRG with a two-matrix-product block contraction, 450 multiplets.
- **block2:** M = 700.

| Machine | block2 | ed-compiler |
|---|---|---|
| one core of the laptop | 113 s | 93 s |
| 8 cores of the CPU node | 167–179 s | 251–258 s |

The two codes do the same arithmetic. block2 runs its block loop on all cores, while ours is single-threaded Python;
two warm-up sweeps take 40 of our 93 s.

With the U(1) layer engine (32 threads) the comparison splits:
- the singlet: block2 is 3.9× faster;
- the triplet: ed-compiler takes 775 s against 3871 s;
- both sectors together: ed-compiler is 3.1× faster.

The scripts are in [`explore/dmrg`](../explore/dmrg) (`su2_dmrg.py`, `su2_gemm.py`, `kagome_bench.py`).

## Published runs on other hardware

The problem is the periodic Heisenberg chain at zero momentum with reflection, in the same symmetry block.

| Size | Published | ed-compiler, one H100 |
|---|---|---|
| 36 sites | XDiag paper, one node of Xeon Platinum 8360Y, 64 threads: 7.60 s per step | 0.026 s |
| 40 sites | XDiag paper, same node: 131 s per step | 1.03 s |
| 40 sites, spin flip | lattice-symmetries, 2 × EPYC 7H12 (128 cores): 124.6 s per product | 0.25 s |

These rows compare time to solution on different hardware, not the methods alone.

## Time per basis state

These numbers are the time of one product divided by the number of basis states.

| Run | States | Time | Time per state |
|---|---|---|---|
| Wietek & Läuchli (2018), kagome 48, 10,240 cores | 8.4 × 10¹⁰ | 258 s | 3.1 ns |
| XDiag (2025), chain 40, 64 threads | 1.7 × 10⁹ | 131 s | 76 ns |
| ed-compiler, kagome 36 J1–J2 block, one H100 | 3.6 × 10⁸ | 0.148 s | 0.41 ns |

The largest clusters (48–50 spins) need 0.2–2.6 TB per vector. That is why they still run on CPU clusters.

## 42 sites: one node of four GPUs against a distributed CPU run

| Run | Basis | Hardware | Per Lanczos step |
|---|---|---|---|
| ed-compiler, kagome 42b torus, Heisenberg, Γ with spin flip, one symmetry block | 9,611,848,877 states (of 538,257,874,440 with S_z = 0) | one node, 4 × H100 | 5.2 s |
| XDiag paper, Table 2: spin-1/2 Heisenberg, N = 42, U(1) only | 5.4 × 10¹¹ states (the whole S_z = 0 sector) | 18,432 MPI processes (Xeon Platinum 8360Y nodes) | 31.4 s |

- **Different problems.** XDiag's distributed blocks do not use lattice symmetries, and the paper does not name the lattice of this run. Our block is one of the symmetry sectors of S_z = 0, which is what a ground state or a gap needs.
- **Per step:** 4 × 5.2 = 21 GPU-seconds for ed-compiler, against 18,432 × 31.4 s ≈ 160 core-hours for XDiag.
- **Each of our four Γ blocks** converged in 19–37 minutes. The lowest level is −18.401988921747797, in the irrep X0 with odd spin flip.

## Largest problems on one GPU

- **Largest single block:** the periodic chain with 42 sites, A1, 6,407,924,300 states, FP32 vectors. One product takes 3.13 s and the Lanczos run 182 s, using a 61.4 GiB memory pool.
- **SU(2) × momentum ED** (`explore/su2ed`): the kagome 36 singlet at Γ has 39,815,544 real coefficients.
  - One product takes 0.287 s and the Lanczos run 92.6 s.
  - E0 = −15.781555118991, against −15.781555118990687 from S_z diagonalization.
  - The 18, 24, 30 and 36-site tori reproduce the known lowest energies and triplet gaps.
