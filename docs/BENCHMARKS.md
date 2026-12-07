# Benchmarks against other packages

Every comparison uses one problem: the same Hamiltonian, the same symmetry sector and the same ground-state energy.
Both codes ran on the same machine, unless a section says otherwise.

Times are wall-clock seconds; memory is the peak resident set of the process for CPU runs and the peak device memory
in use (`nvidia-smi`) for GPU runs. All comparisons below were measured again on 7 December 2026 with main `3ca6403`,
each pair one after the other in one job on the same node; the full record is
[`benchmarks/results/2026-12-07_outside-codes-rerun`](../benchmarks/results/2026-12-07_outside-codes-rerun/README.md).

Machines:
- **CPU node:** a 64-core Intel Xeon Gold 6548Y+ node.
- **GPU:** an NVIDIA H100 80 GB.
- **Laptop:** an Apple M2 Pro.

![time and peak-memory ratios](../benchmarks/results/2026-12-07_outside-codes-rerun/compare_1207.png)

(a) time of the other package / time of ed-compiler; (b) peak memory of the other package / that of ed-compiler.
Grey: the other package needs less. ITensor's memory is not shown: its CUDA memory pool fills the card.

## Exact diagonalization: XDiag 0.6, same CPU node

Ground state of the same symmetry block, 64 threads for both codes, whole process.

| Cluster | Block (dimension) | XDiag | ed-compiler | Time | Memory |
|---|---|---|---|---|---|
| Heisenberg chain, 36 sites | k = 0 (2.5 × 10⁸) | 536.9 s, 43.9 GiB | 38.6 s, 47.0 GiB | 13.9× | 0.93× |
| square 6 × 6 | k = 0 (2.5 × 10⁸) | 587.5 s, 43.9 GiB | 69.7 s, 47.0 GiB | 8.4× | 0.93× |
| kagome 36, stored matrix / table | Γ, space group (6.3 × 10⁷) | 146.4 s, 108.2 GiB | 45.1 s, 27.2 GiB | 3.2× | 4.0× |
| kagome 36, on the fly | same | 824.6 s, 38.2 GiB | 342.6 s, 1.6 GiB | 2.4× | 23× |

For the kagome block XDiag ran with its fastest single-node setting (3-sublattice basis, stored CSR matrix) and with
its default (automatic basis, on the fly). Per Lanczos step: chain 5.81 vs 0.51 s, square 10.2 vs 1.49 s, kagome
0.76 vs 0.24 s (stored) and 3.34 vs 2.29 s (on the fly). An earlier per-step measurement on the triangular 36 cluster
(Γ, all symmetries; 21 November) gave 2.81 s for XDiag and 0.115 s for ed-compiler; it was not repeated.
Scripts: [`bench/ed/e2e_xdiag.jl`](../bench/ed/e2e_xdiag.jl), [`bench/ed/e2e_xdiag_opts.jl`](../bench/ed/e2e_xdiag_opts.jl),
[`bench/ed/e2e_edc.py`](../bench/ed/e2e_edc.py), [`bench/ed/sz_same_block_cpu.py`](../bench/ed/sz_same_block_cpu.py).

## Exact diagonalization and DMRG: SciPy and TeNPy, same CPU node

The model is the 24-spin kagome YC6 cylinder at S_z = 0.

| Code | Work | Threads | Theirs | ed-compiler | Time | Memory |
|---|---|---|---|---|---|---|
| SciPy (CSR matrix + `eigsh`) | ground state (579 products vs 112) | 1 | 75.5 s, 4.04 GiB | 8.44 s, 0.41 GiB | 8.9× | 9.8× |
| TeNPy, two-site DMRG χ = 1200 | energy to 10⁻⁸ (ours: D = 600) | 8 | 93.4 s, 0.94 GiB | 4.07 s, 0.42 GiB | 23× | 2.2× |

The scripts are in [`bench/compare/summer`](../bench/compare/summer).

## DMRG: block2 with SU(2), CPU

The model is the 60-spin kagome YC6 cylinder. Both codes use SU(2) multiplets: block2 0.5.4 with M = 700, ed-compiler
the (j, k) layer DMRG ([`explore/dmrg/su2_split3.py`](../explore/dmrg/su2_split3.py)) with 450 multiplets for the
singlet and 600 for the triplet. Singlet: time until the energy error is below 10⁻⁴ J (both end at 5.6 × 10⁻⁵).
Triplet: time until 5 × 10⁻⁴ J above the lowest energy found (block2 ends 3.4 × 10⁻⁴ above it).

| State, cores | block2 | ed-compiler | Time | Memory |
|---|---|---|---|---|
| singlet, 8 cores | 156.0 s, 1.24 GiB | 68.2 s, 0.57 GiB | 2.3× | 2.2× |
| singlet, 64 cores | 122.7 s, 3.78 GiB | 78.2 s, 0.66 GiB | 1.6× | 5.7× |
| triplet, 8 cores | 2232 s, 2.20 GiB | 169.5 s, 0.93 GiB | 13× | 2.4× |
| triplet, 64 cores | 1310 s, 5.46 GiB | 142.4 s, 1.02 GiB | 9.2× | 5.4× |

Our solve does not speed up beyond 8 threads, which is why the singlet lead is smaller on the full node.

## DMRG: ITensorMPS.jl with CUDA, same H100

The model is the 60-spin kagome YC6 cylinder at S_z = 0 and D = 2400.

| Code | Time | Energy | Device memory |
|---|---|---|---|
| ITensorMPS.jl, dense tensors, CUDA, retuned sweep schedule | 640.3 s | −26.6445034613 | 79.2 GiB (whole card) |
| ed-compiler, layer DMRG on the GPU (default engine) | 42.4 s | −26.6445477534 | 11.0 GiB |

ed-compiler is 15.1× faster and reaches the lower energy. The scripts are [`bench/dmrg/gpu/itensor_kagome.jl`](../bench/dmrg/gpu/itensor_kagome.jl) and
[`bench/dmrg/gpu/bench60.py`](../bench/dmrg/gpu/bench60.py) (`sharedslab`).

## Finite-temperature Lanczos: GPU code of Ghassemi Tabrizi & Kühne, same H100

The problem is the benchmark of arXiv:2607.17429: the kagome 36 cluster (2,2),(−2,4) at M = 0, with 30 symmetry blocks,
R = 8 random vectors and 60 Lanczos steps.

| Code | Time | Device memory | Host memory |
|---|---|---|---|
| their program (MATLAB/CUDA) | 1531.8 s | 29.8 GiB peak (15.6 GiB during the Lanczos phase) | 38.5 GiB |
| ed-compiler, products computed on the fly | 526.5 s | 28.9 GiB | 0.56 GiB |
| ed-compiler, stored tables | 226.3 s | 65.1 GiB | 0.50 GiB |

ed-compiler is 6.8× faster with stored tables, at 2.2× their peak device memory. Their paper reports 1013 s (FP32)
and 665 s (FP16) on a B200. The script is [`bench/ftlm/ftlm.py`](../bench/ftlm/ftlm.py).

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
