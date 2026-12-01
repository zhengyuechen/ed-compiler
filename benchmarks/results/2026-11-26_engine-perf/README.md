# Engine performance line 2026-11-26: H100 acceptance of four optimizations

All timings on the cluster H100 80GB, measured within the same job in A B B A or alternating order; times are New York time.

## 1. SubEngine host table-build cache: merged into main (83f3888)

Site permutations, group multiplication, little groups and irreps are memoized per torus object; for the same set of group elements, the K-action table, stabilizer table, byte table and combined index table go into a bounded LRU (default 4 entries, 1 GiB, read-only arrays). `EDC_SUB_CACHE=0` returns to the old path.

| 36b ((3,0),(-2,4)), S_z=0, 30 sectors | before | after |
|---|---:|---:|
| host table build total (Mac) | 0.34 s | 0.025 s |
| host table build total (the cluster Xeon) | 1.094 s | 0.091 s |

The generated CUDA source and the 17 host tables are byte-identical block by block (5 passes, 300 blocks in total). Reference job r2-q0-small (4718191, kq0.py, 8 tori, 279 sectors) rerun unchanged as a test run: energies, iteration counts and dimensions of the 279 blocks are bitwise identical to the reference, χ_E difference 0. Of 19 GPU regression tests, 18 pass; test_levels_bound times out at 1200 s on both old and new code, with line-by-line identical output before the timeout.

## 2. Compilation: single module + precompile: merged into main (f85f3c8)

When stored connections exist, only the stored source (a superset of the main source) is compiled, and the sources that differ between sectors are compiled with parallel threads before the scan starts (`edc_sub.precompile`; on by default for sector all in `edc_cli`).

Wall clock of the whole r2-q0-small job, from process start to end (a test run on <node>, 4718848 on <node>; between the two jobs the comparison is cross-node, the rows within each job are on the same GPU):

| code | cold compile cache | warm compile cache |
|---|---:|---:|
| da65813 (before) | 212.98 s | 73.76 s / 73.60 s |
| + host cache | 208.48 s / 212.73 s | 68.96 s |
| + single module | 172.46 s | 68.96 s |
| + single module + precompile (thread, 3 threads) | **132.36 s / 135.26 s** | 70.46 s |
| + single module + precompile (process) | 171.95 s | — |
| + single module + precompile (serial) | 177.06 s | — |

Sources to compile per scan drop from 5 to about 3 (16 scans, 46 in total). In all 10 runs the 279 blocks are bitwise identical to 4718191. 11 GPU regression tests pass. On a warm start, precompile costs about 1.5 s extra.

## 3. LayoutEngine: batched `_canon`: merged into main (fe55db2)

36d ((2,2),(-2,4)) S_z=0, Γ, X0, flip=+1, dimension 31,527,894, each in a fresh independent process:

| | cold cache loop | cold cache batched | warm cache loop | warm cache batched |
|---|---:|---:|---:|---:|
| construction | 31.45 s | 27.62 s | 3.50 s | 2.25 s |
| of which cold compile | about 28 s (61 kernels, 57 of them cupy generic kernels, not recompiled once the cache is shared) | same as left | 0 | 0 |
| solve (166 steps) | 3.58 s | 3.56 s | 2.42 s | 2.44 s |
| eigenvector recovery | 2.31 s | 2.31 s | 2.31 s | 2.31 s |
| process total wall clock | 39.8 s | 35.9 s | 10.5 s | 9.0 s |
| nvidia-smi peak | 10,269 MiB | 12,135 MiB | 7,365 MiB | 10,295 MiB |

E = -15.78155511899068, true residual 8.52e-8, identical in all four. The 6 layout tables are byte-identical; the full GPU comparison over 1,105 blocks (including 115 antiunitary blocks) passes. The batched version uses about 3 GB more temporary GPU memory during construction.

## 4. 36d twisted ED, real FP64 path: on branch `twist-real` (not merged)

Applies to: sectors where the Hamiltonian is real (zero twist and π twist in the seam gauge) and the character is real, i.e. K=0 and K=g/2 for even g, K=0 for odd g. 36d (g=6): K=0, 3.

36d π twist (0,1), S_z=0, same GPU (a test run; the real rows used code from before the dot-product fix, see below for GPU memory):

| | K=0 complex | K=0 real | K=3 complex | K=3 real |
|---|---:|---:|---:|---:|
| per step | 0.671 s | 0.612 s | 0.671 s | 0.612 s |
| steps | 348 | 374 | 390 | 379 |
| Lanczos | 233.5 s | 228.9 s | 261.8 s | 232.1 s |
| whole-run wall clock | 236.9 s | 231.8 s | 265.5 s | 235.2 s |
| nvidia-smi peak | 62,995 MiB | 45,529 MiB | 62,995 MiB | 45,529 MiB |
| E0 difference from archive | 0 | -1.8e-15 | 0 | 1.8e-15 |
| E1 difference from archive | 0 | 5.9e-11 | 0 | -7.3e-12 |
| Ritz residual estimate E0 / E1 | 1.3e-11 / 9.5e-6 | 2.2e-12 / 9.9e-6 | 1.1e-8 / 8.8e-6 | 1.6e-8 / 8.6e-6 |

check (12, 18b, 24 vs scipy; 18b, 24, 30 vs GPUKEngine; 40 real-vs-complex pairs) all pass; maximum relative difference real vs complex 9.2e-14. Per step only 9% faster: this kernel searches representatives on the fly and is compute-bound. The real run has a different random initial vector, so the step counts also differ.

The GPU memory in the real rows above includes one dot-product temporary vector (`cp.dot` on 15×10^8 elements allocates a full temporary vector). After switching to blocked `cupy.cublas.dot` (branch twist-real, current head f72d42a, rebased onto main and including 36a/b/c):

| 36d π twist (0,1), S_z=0, K=0 | complex | real |
|---|---:|---:|
| GPU memory pool | 60.93 GiB | 35.94 GiB |
| whole-run peak, energies only (nvidia-smi) | 62,995 MiB | 37,401 MiB |
| per step / Lanczos | 0.673 s / 234.1 s (348 steps) | 0.604 s / 226.0 s (374 steps) |
| true residual ‖Hv−Ev‖₂ of the first two levels | 1.34e-11 / 9.53e-6 | 2.21e-12 / 9.84e-6 |
| difference of replayed α, β from the original run | 0 | 0 |
| whole-run peak including true-residual replay | 63,123 MiB (vector accumulated on host) | 48,941 MiB (accumulated on GPU) |
| replay time (two levels) | 1,485.9 s | 462.5 s |

(Job 4719545; the true residuals agree with the Ritz estimates.)

## 5. SU(2)-native projection: on branch `su2-perf` (based on the unmerged su2-sym)

The same state, 48 sites S=1 K=0, D=3000:

| | cut_check=full | cut_check=value |
|---|---:|---:|
| total time | 208.2 s | 135.2 s |
| nvidia-smi peak | 7,445 MiB | 7,327 MiB |
| H, HT, T/P/PT expectation values and weights | bitwise identical to b7af4b0 | bitwise identical to full |
| H / HT difference between the two cuts | 1.5e-14 / 2.2e-16 | not run |
| projected energies E± | -20.81936514033949 / -20.81681386698614 | not computed |

Rule: formal reports of projected energies use full; when only H, HT and weights are measured, value may be used, with "not run" marked in the results. The profile shows that the H terms of the T pairing take about 350×10^4 matrix multiplies at only 1.4–1.9 TF/s; the bottleneck is Python and kernel launches. The deduplication cache had 0 hits and is now off by default.

## 6. Whole-run precompile: merged into main (4a1cee4)

`edc_sub.precompile_many` compiles all sources needed by every scan at once at job start (r2-q0-small: 16 scans, 279 blocks, 46 distinct sources, 8 threads). Same-GPU a test run:

| | per-scan precompile | whole-run precompile |
|---|---:|---:|
| cold compile cache | 131.6 s / 131.5 s | **112.6 s / 111.9 s** |
| warm compile cache | 69.7 s | 72.0 s |

Energies, iteration counts and dimensions of the 279 blocks are bitwise identical to 4718191.

## 7. Far terms of the 48-site SU(2) torus DMRG: merged into main (c858e93)

At D=4000 (16,288 states), production a test run took 4755 s in total, of which the 12 closing sweeps took about 260 s each. One closing sweep split out from the stored state t48_S1K1c4_D4000.pkl (a test run, 238 s): the far terms (couplings that skip one layer) take 56%, of which the host part of environment growth is 65 s and the product terms through the central layer about 65 s. Change: far environments grow on the GPU (`FAR_ENV=dev`, default).

Same H100, same stored state, two closing sweeps each:

| | old (production) | new |
|---|---:|---:|
| wall clock per sweep | 251.6 / 230.7 s | **185.9 / 173.4 s** |
| environment growth | 82.4 / 77.3 s | 14.8 / 14.4 s |
| solve (build + Lanczos) | 116.6 / 107.2 s | 120.7 / 109.9 s |
| move (of which host SVD) | 52.3 (44.8) / 46.1 (40.6) s | 50.2 (42.4) / 49.0 (42.1) s |
| energy | −20.836620004265299 / −20.836625948922638 | difference 1.1e-14 / 4e-15 |
| product count, truncation weight, peak GPU memory pool | 249 / 244, ≈2e-15, 64.9 GiB | same |

The through term is already compute-bound on the GPU: on the largest two layers each product is 4.6 TFLOP, about 190 ms (about 24 TF/s, a test run). The U-layout version (`FAR_THROUGH=ulayout`) is less than 2% faster and is kept as an option. Check script `explore/kagome_gap/torus/far_dev_check.py`: products vs host reference ≤ 6e-16, environments ≤ 1.9e-15, closing-sweep energies from the same stored state ≤ 1.1e-14. The production copy (kagome_gap/code/phys/su2repo) is unchanged.

## 8. Through term rewritten in "stacked" form: merged into main (a683983)

Breakdown of one product on a large layer (n = 1.76×10^8): 358 ms in total, of which the through term 190 ms (4.6 TFLOP, 24 TF/s), the left and right gathers 45 ms each (1.2 TB/s), GR / GL matrix multiplies 36 / 28 ms, the rest 14 ms. Change: following the structure of the nearest-neighbor terms, the through term is written as two stages of large matrix multiplies: first Y = U_lb1 (cf O_R^T), then a gather by SU(2) weights into a stack S ordered by left label, finally out_la2 += [O_L …] S. The operation count drops from 4.6 to 2.1 TFLOP; Y and S are placed in the SR, SL scratch buffers that the nearest-neighbor terms have finished with (exactly the same size), so no extra GPU memory is used. Default `FAR_THROUGH=stacked`.

Same H100, vs the original production code, same D=4000 stored state, two closing sweeps each:

| | original production code | current main |
|---|---:|---:|
| wall clock per sweep | 247.3 / 225.8 s | **133.6 / 130.8 s** (1.85× / 1.73×) |
| product plan build | 48.1 / 25.3 s | 4.9 / 4.6 s |
| Lanczos | 88.2 / 86.7 s | 74.8 / 73.2 s |
| environment growth | 71.0 / 73.1 s | 14.1 / 13.9 s |
| move (host SVD) | 39.7 (33.6) / 40.6 (34.0) s | 39.5 (33.3) / 39.0 (33.6) s |
| peak GPU memory pool / nvidia-smi | 64.9 GiB / 67,115 MiB | **52.0 GiB / 53,855 MiB** |
| energy | −20.836620004265299 / −20.836625948922638 | difference 3e-15 / 7e-15 |

Product count (249 / 244) and truncation weight unchanged. GPU checks (far_dev_check, including a set with deliberately dirtied scratch buffers; check gpuenv; pcheck) all pass.

## 9. SVD of the move step on the GPU: merged into main (ae91ada)

The host SVDs of one closing sweep: 314 calls, 33.3 s in total, of which 32 wide matrices with ≥ 10⁷ elements (about 350 × 5×10^4) take 23.1 s, about 1 s each in numpy. The same matrices take only 0.054–0.068 s with cuSOLVER gesvd (including round-trip transfer); singular values differ from numpy by ≤ 1.1e-14, kept subspace ≤ 5e-14, reconstruction error ≤ 7e-15. Change: the move in su2_dmrg now calls `self._svd` (default still numpy); the GPU engine uses cupy.linalg.svd for matrices with ≥ 10⁵ elements (`SU2_SVD_DEV_MIN`).

Same H100, same code, only this one switch changed:

| | host SVD | GPU SVD |
|---|---:|---:|
| wall clock per sweep | 132.7 / 129.9 s | **104.1 / 101.4 s** |
| move (of which SVD) | 39.0 (33.1) / 38.6 (33.1) s | 10.4 (4.4) / 9.7 (3.9) s |
| energy | −20.836620004265296 / −20.836625948922645 | difference 7e-15 / 7e-15 |

Product count, truncation weight and peak GPU memory (52.0 GiB) unchanged. Compared with the original production code on the same node (<node>, a test run): 247.3 / 225.8 s → 104.1 / 101.4 s (2.4× / 2.2×).

## 10. Block gather kernel and scratch zeroing: merged into main (447c886)

Real gather plans of layers 3 and 4: sl 45.1 ms, sr 44.8 ms, through-term gather 43.2 ms; the three full-block zeroings of SL / SR / S take 4.5 ms each. The new kernel bgather4 handles 8 "virtual rows" (row, slice) per thread block, with the slice innermost, no division in the inner loop and unchanged summation order: 40.2 / 41.2 / 31.9 ms, output bitwise identical. In addition, the gather plan itself now writes 0 into the blocks it does not cover, instead of zeroing the whole block.

Same H100, same D=4000 stored state, two closing sweeps each:

| | main | without zeroing | without zeroing + new kernel |
|---|---:|---:|---:|
| wall clock per sweep | 105.3 / 101.5 s | 102.8 / 99.8 s | **94.5 / 89.7 s** |
| Lanczos | 75.3 / 73.6 s | 72.4 / 70.9 s | 67.2 / 65.2 s |
| energy | −20.836620004265303 / −20.836625948922638 | bitwise identical | bitwise identical |

`far_dev_check.py` has a new item: before a whole product, SL / SR are filled with garbage values; with the zero-block writes removed it fails with an error of 3e99 (the control check works).

## 11. Full-step measurement: the D=3000 → 4000 production step

Same stored state t48_S1K1c_D3000.pkl, same parameters (`ladder 4 4 0 2 1 Ds=4000 close=12 tol=1e-5 gpu=1 gpu_env=1`), main 447c886 vs production a test run (a test run, <node>; a different node from production):

| | production 4718645 | main 4739734 |
|---|---:|---:|
| total for this D | 4755 s | **2382 s** |
| closing sweep average (12 sweeps) | 260.0 s | 115.6 s |
| expansion sweeps (4 sweeps) | about 1635 s (total minus closing) | 225.9 + 265.1 + 254.1 + 250.0 = 995 s |
| solve / move / environment | 1946 / 1404 / 1400 s | 1281 / 796 / 300 s |
| peak GPU memory pool | 68.4 GiB | 56.9 GiB |
| energy after expansion / after 12 closing sweeps | −20.83592276 / −20.83661287 | −20.83592459 / −20.83661368 |

On both sides the energy change of the last closing sweep is −8.6e-6, so the degree of convergence is the same; the energies are not bitwise identical (GPU SVD differs in gauge and rounding, and the expansion uses a random sketch). Expansion sweeps now take 42%.

## Two items handed over (citing the acceptance results of the responsible sessions)

- Stored-file reuse in triplet-source (branch triplet-source 40c4440): the 30-site job drops from 3 min 47 s to 1 min 00 s, nvidia-smi peak 26,181 → 18,743 MiB, R_L, w_min, source norm and momentum weights bitwise identical (a test run → 4718854).
- YC8 two-layer joint replay (branch joint-replay): D=120 check, 178 items pass; at D=1560 the one-layer part matches 4718052 and is 33% faster; for the two-layer part see that session's report.

## Reproduction

Scripts are in ed-compiler `bench/subcache_ab/` (the README has the commands); the cluster directory `${EDC_ROOT}/subcache/`.
