# ed-compiler speed comparison (2026-11-21)

the author asked: "Can ED alone be faster than what all the other recent papers did? Do a full comparison." The literature numbers were read from the original papers by a subagent (last three years first; table locations in
`notes/LOG.md` §28); our numbers were all measured today on the cluster, raw output in `results/2026-11-21_200000_comparison/`.

## In one sentence
- **Faster than CPU programs**: compared with XDiag and lattice-symmetries on the same problem, 2–8× faster on similar hardware, and tens to thousands of times faster in the preparation stage; one H100
  is 100–200× faster than one CPU node in their papers.
- **Not faster than the newest GPU program**: Ghassemi Tabrizi & Kühne (2026-07), on its own benchmark: one B200 (single precision) takes 1013 s; ours on one H100
  (double precision) takes 2505 s, 2.5× slower. 4 H100s in parallel take 699 s, but that is bought with more hardware.
- **Scale does not exceed the records**: the largest in the literature is 48–50 sites (thousands to ten thousand CPU cores); our largest is kagome 42 (96×10^8 dim, 4 H100s).

## 1. Same machine, same sector (we ran XDiag 0.6 ourselves, the cluster 64-core Xeon Gold 6548Y+)
| Problem | XDiag per step | ours per step | ratio | preparation stage XDiag / ours |
|---|---|---|---|---|
| triangular 36 sites (2100×10^4 dim) | 2.81 s | 1.04 s | 2.7× | 652 s / 0.5 s |
| kagome 36 sites (6300×10^4 dim) | 4.18 s | 2.30 s | 1.8× | 258 s / 0.6 s |
| Hubbard 4×4 (130×10^4 dim, 64 threads) | 0.316 s | 0.011 s | 28× | |
| Hubbard 18 sites (1600×10^4 dim, 64 threads) | 1.127 s | 0.142 s | 7.9× | |

This is the cleanest comparison: same node, same sector, energies agree to within 10⁻¹¹.

## 2. Comparison with published numbers (same problem, same dimension; different hardware)
| Paper | Problem (sector dim) | Theirs | Ours: 64-core CPU node | Ours: one H100 |
|---|---|---|---|---|
| XDiag, arXiv:2505.02901 (2025) Table 1 | Heisenberg chain 36 (126,068,558) | 7.60 s/step (2×Xeon 8360Y, 64 threads) | 1.36 s | 0.068 s |
| same as above | chain 40 (1,723,176,308) | 131 s/step | 29.2 s | 1.26 s |
| lattice-symmetries, arXiv:2308.16712 (2023) Figs. 7, 9 | chain 40, with spin flip (861,725,794) | 124.6 s/multiply, preparation 102 s (2×EPYC 7H12, 128 cores) | 15.0 s, preparation 3.2 s | 0.63 s |
| same as above | chain 42 (3,204,236,779) | 509.6 s, preparation 408 s | 66.8 s, preparation 9.9 s | 2.84 s |
| Ghassemi Tabrizi & Kühne, arXiv:2607.17429 (2026) Table 3 | kagome 36 finite-temperature Lanczos: all symmetry blocks with M=0, 8 random vectors × 60 steps per block | 1013 s (one B200, FP32); 665 s (FP16) | — | 2505 s (FP64); 4 GPUs in parallel 699 s |

Notes:
- The sector dimensions we compute agree with those given in both papers (the two lattice-symmetries numbers are bitwise identical), so it is the same problem.
- The XDiag numbers are "one Lanczos step" (including a few vector operations); ours are "one matrix multiply".
- Our CPU (2024 model) is newer than theirs (2019, 2021 models), with about 1.6× higher memory bandwidth, so part of the ratios in the CPU column is hardware.
  Only the same-node numbers in Section 1 are the pure method difference.

## 3. Head-to-head comparison with the newest GPU program (last row of Section 2)
- Same computation: kagome 36 (same cluster as the paper, group C6v ⋉ T, 144 elements), M=0 with 90.75×10^8 dim in total; we split it into 30 symmetry blocks (total 30.25×10^8 dim,
  dimension times multiplicity summed gives 90.75×10^8), 8 Lanczos chains × 60 steps per block. The lowest Ritz values of the two run modes agree to within 10⁻¹⁵.
- One H100: 2505 s in total (sum of the times of the 30 blocks; the blocks ran spread over 4 GPUs, wall clock 699 s).
- Possible reasons they are faster (from their paper, not measured by me): B200 is stronger than H100 (about 2.4× the memory bandwidth, larger cache); single-precision vectors; irreducible representations that can be made real
  are all switched to real arithmetic (almost all of our 30 blocks are complex); with two-dimensional irreducible representations the blocks are smaller (by a group-theory estimate, about 17% less total dimension).
  How much each contributes cannot be separated: their program is MATLAB + CUDA, the cluster has no MATLAB, so it cannot be run on the same GPU.
- I tried two ways of "computing 8 vectors at once"; both were slower than one at a time (4493 s and 5736 s). This shows that the bottleneck of our kernel is the integer arithmetic
  and table lookups for finding representatives and indices, not memory reads; for it this route does not work.

## 4. Scale (background, not a same-problem comparison)
| Source | Largest problem | Hardware | Per matrix multiply |
|---|---|---|---|
| Wietek & Läuchli 2018 (origin of the method) | kagome 48 (8.4×10¹⁰), square lattice 50 (3.2×10¹¹) | 10240 / 3456 CPU cores | 258 s / 3304 s |
| XDiag 2025 (MPI, U(1) only) | 42 sites (5.4×10¹¹) | 18432 processes | 31.4 s |
| Nakano & Sakai 2023 | Shastry–Sutherland 48 (3.2×10¹³) | Fugaku, 65536 nodes | not given |
| ours | kagome 42 (9.6×10⁹) | 4 H100s | 5.2 s |

## 5. What is still missing for (c) to really be "faster than all recent ones"
1. Compare on hardware of the same class as B200, or find a way to run their program on the same GPU (needs MATLAB; downloading their code requires asking you first).
2. Single-precision vectors (their default).
3. Switch complex blocks to real arithmetic (combining k and −k, and mutually conjugate representations).
4. Reduce the integer work per matrix element (the representative-finding part).
5. Multi-GPU: something we already have and their paper lists as the "next step".

## Resources
For the comparison today, about 4.5 H100-hours and 7 CPU core-hours were used.
