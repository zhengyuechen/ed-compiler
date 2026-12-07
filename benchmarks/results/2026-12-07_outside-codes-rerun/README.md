# Other packages against ed-compiler main 3ca6403: time and peak memory on the same machine (2026-12-07)

Every comparison in `docs/BENCHMARKS.md` had been measured with an older version (21–28 November); all of them were
run again with main `3ca6403`. In each comparison both codes ran one after the other in one job, on the same node (and
the same H100 for the GPU rows), with the same problem, symmetry sector and accuracy target. Peak memory: for the CPU
rows the peak resident set of the process (`/usr/bin/time`, `%M`); for the GPU rows the device memory in use reported
by `nvidia-smi`, sampled every 0.5 s during that run only. 1 GiB = 2^30 bytes.

![time and peak-memory ratios](compare_1207.png)

*(a) Time of the other package divided by the time of ed-compiler. (b) Peak memory of the other package divided by
that of ed-compiler: host memory for the CPU rows, device memory for the GPU rows. Grey: the other package needs less.
No bar: not measured like-for-like (ITensor's CUDA memory pool fills the card, with or without the pool). Numbers and
definitions in the tables below; `rows.json` holds every ratio and both raw values.*

## Exact diagonalization, CPU

**XDiag 0.6**, one exclusive 64-core Xeon Gold 6548Y+ node, 64 threads each; ground state of the block, whole
process wall time (set-up, Lanczos to XDiag's default stop, our stop at 1e-12 change of the lowest Ritz value).

| Problem | Block (dimension) | XDiag | ed-compiler | Time | Memory |
|---|---|---|---|---|---|
| chain 36, k = 0 | 252,088,496 | on the fly: 536.9 s (5.81 s per step, set-up 214 s), 43.9 GiB | on the fly: 38.6 s (0.507 s per step), 47.0 GiB | 13.9× | 0.93× |
| square 6 × 6, k = 0 | 252,091,362 | on the fly: 587.5 s (10.22 s per step, set-up 155 s), 43.9 GiB | on the fly: 69.7 s (1.49 s per step), 47.0 GiB | 8.4× | 0.93× |
| kagome 36 (2,2),(−2,4), Γ, trivial irrep of the space group (144) | 63,044,766 | fastest setting (3-sublattice basis, stored CSR matrix): 146.4 s (0.763 s per step), 108.2 GiB | stored table (`edc_sub`): 45.1 s (0.242 s per step), 27.2 GiB | 3.2× | 4.0× |
| same | same | default (automatic basis, on the fly): 824.6 s (3.34 s per step, set-up 345 s), 38.2 GiB | on the fly: 342.6 s (2.29 s per step), 1.6 GiB | 2.4× | 23× |

Energies agree to 1e-11 (chain −15.976235822052 / −15.976235822056, square −24.439397399299 / −24.439397399302,
kagome −15.781555118965 / −15.781555118975). Drivers: `bench/e2e_xdiag.jl`, `bench/e2e_xdiag_opts.jl`,
`bench/export_cluster_text.py`, `bench/e2e_edc.py`, `bench/sz_same_block_cpu.py`.

**SciPy** (CSR matrix of the S_z sector + `eigsh`), 24-spin kagome YC6 cylinder (`bench/summer_compare/bonds_24.txt`),
one thread pinned to one core, one route per process (`ROUTE=` in `ed_compare.py`):

| Code | Build + ground state | Products | Peak memory |
|---|---|---|---|
| SciPy 1.18.1, `eigsh` (tol 0) | 75.5 s (build 7.4 s, 716 MiB matrix) | 579 | 4.04 GiB |
| ed-compiler, S_z sector, stored connections | 8.44 s (build 0.12 s, 247 MiB table) | 112 | 0.41 GiB |
| ed-compiler, S_z sector, on the fly | 11.2 s | 112 | 0.17 GiB |

Time 8.9×, memory 9.8× (stored). E = −10.867449539685 / −10.867449539665.

## DMRG, CPU

**TeNPy 1.1.1** two-site DMRG against our CPU layer DMRG (S_z and momentum around the cylinder), same 24-spin
cylinder, 8 threads on 8 cores of one exclusive node, time from the start to the first sweep within 1e-8 of the exact
energy: TeNPy χ = 1200 93.4 s, peak 0.94 GiB; ours D = 600 4.07 s, peak 0.42 GiB. Time 23×, memory 2.2×. (To 1e-6:
TeNPy χ = 600 31.6 s, ours D = 600 2.1 s.)

**block2 0.5.4** SU(2) DMRG against our (j, k) SU(2) layer DMRG (`explore/dmrg/su2_split3.py`: C/OpenMP solve,
chained BLAS products for moves and environments), 60-spin kagome YC6 cylinder (7 rings), same node for each pair,
Xeon Gold 6548Y+. Schedules as in `2026-11-24_b2-vs-jk` (block2: bond 100, 100, 400, 400, then M; ours: two warm-up
round trips, expansion 1e-2 … 1e-6, two closing round trips).

| State, cores | block2 | ed-compiler | Time | Memory |
|---|---|---|---|---|
| S = 0, 8 cores, to 1e-4 of −26.64456 | M = 700: 156.0 s (whole run 301.7 s, final error 5.6e-5), 1.24 GiB | 450 multiplets: 68.2 s (whole run 112.2 s, final error 5.6e-5), 0.57 GiB | 2.3× | 2.2× |
| S = 0, 64 cores, same target | M = 700, 64 threads: 122.7 s (whole 248.3 s), 3.78 GiB | 450, OpenMP 64 / BLAS 8 threads: 78.2 s (whole 119.6 s), 0.66 GiB | 1.6× | 5.7× |
| S = 1, 8 cores, to 5e-4 of −26.508446 | M = 700: 2232 s (whole 3215 s, final −26.5081096), 2.20 GiB | 600 multiplets: 169.5 s (whole 275 s, final −26.5084464), 0.93 GiB | 13× | 2.4× |
| S = 1, 64 cores, same target | M = 700: 1310 s (whole 1858 s), 5.46 GiB | 600, OpenMP 64 / BLAS 8: 142.4 s (whole 215.7 s), 1.02 GiB | 9.2× | 5.4× |

The S = 1 reference −26.508446 is the lowest energy of these runs (ours, 600 multiplets); block2 at M = 700 ends
3.4e-4 above it. With 64 BLAS threads our moves slow down (whole S = 0 run 200.7 s instead of 119.6 s); the table uses
8 BLAS threads. Our solve does not gain from 8 to 64 threads (S = 0 to 1e-4: 68.2 s at 8, 78.2 s at 64), so on a
full node the lead over block2 is smaller than on 8 cores.

## GPU, one H100 80 GB

**ITensorMPS.jl** (0.4.2 with ITensors 0.9.32, CUDA.jl 6.5.1, dense tensors, the retuned schedule of the earlier
comparison) against our cylinder DMRG (`DMRGGPU3g1slab`, the current default; `bench/dmrg_gpu/bench60.py … sharedslab`),
60-spin YC6, S_z = 0, D = 2400, 16 CPU cores, 4 host threads each:

| Code | Time | Energy | Device memory (nvidia-smi peak) | Host peak |
|---|---|---|---|---|
| ITensorMPS.jl | 640.3 s | −26.6445034613 | 79.2 GiB (the whole card; also with `JULIA_CUDA_MEMORY_POOL=none`, then 811.6 s) | 2.26 GiB |
| ed-compiler, default engine | 42.4 s | −26.6445477534 | 11.0 GiB (CuPy pool peak 10.5 GiB) | 0.79 GiB |
| ed-compiler, `dmrg-move` (the engine of the November number) | 56.1 s | −26.6445477515 | 77.7 GiB | 0.82 GiB |

Time 15.1× (11.4× with the older engine, as in November). ITensor's device need could not be measured: CUDA.jl
returns arrays to the driver only when Julia's garbage collector runs, which happens when an allocation fails.

**GPU FTLM program of arXiv:2607.17429** (MATLAB R2024b + CUDA MEX, its FP32 benchmark deck unchanged) against
`bench/ftlm.py`: kagome 36 (2,2),(−2,4), M = 0, all 30 symmetry blocks, R = 8, N_L = 60, 16 CPU cores each:

| Code | Time | Device memory (nvidia-smi peak) | Host peak |
|---|---|---|---|
| their program | 1531.8 s (its own total; FTLM phase 1217.9 s) | 29.8 GiB (a ~1 s spike while enumerating; 15.6 GiB during the FTLM phase) | 38.5 GiB |
| ed-compiler, stored tables, 8 vectors per pass, FP32 vectors | 226.3 s | 65.1 GiB | 0.50 GiB |
| ed-compiler, on the fly, same | 526.5 s | 28.9 GiB | 0.56 GiB |

Time 6.8× (stored) and 2.9× (on the fly). With stored tables we need 2.2× their peak device memory (4.2× their FTLM
phase); on the fly about the same; they need 77× our host memory. Both sum the block dimensions to C(36,18); lowest
Ritz values −15.780430469 (ours) and −15.781034233 (theirs) differ because the random start vectors differ; each is
identical to its November run.

## Changes against the November numbers

- GPU DMRG 56.6 → 42.4 s (current default engine), and 11 GiB instead of 78 GiB on the card (the pool is emptied
  before every solve and move).
- (j, k) SU(2) DMRG on 8 cores, S = 0 to 1e-4: 251–258 s → 68.2 s (C/OpenMP solve, 682eb97). block2 led 1.4–1.7× on
  8 cores in November; ed-compiler now leads 2.3×.
- FTLM 236 → 226 s; their program 1616 → 1532 s (16 CPU cores instead of 6 for its host phases; its GPU phase unchanged).
- Slower than in November: the single-thread stored product of `edc.Engine` on the 24-spin cylinder, 42.5 → 72.3 ms
  (ground state 5.8 → 8.4 s), and `edc_sub` with a stored table on kagome 36: 39 → 45 s and 13.5 → 27.2 GiB peak
  (table 12.8 → 15.7 GiB). Both after the CPU pass of 682eb97; not yet examined.

## Reproduce

Drivers named in each section. `rows.json` holds every pair (time and memory of both codes); `fig_compare.py rows.json
compare_1207` draws the figure (matplotlib).
