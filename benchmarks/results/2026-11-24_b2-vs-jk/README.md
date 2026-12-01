Copy of research/(internal) (copied 2026-11-30; the original is not maintained here)

# block2 SU(2) and the (j, k) SU(2) layer DMRG on CPU: 60-spin YC6 singlet (2026-11-24)

Problem: kagome YC6, 7 rings (60 spins, `yc6_7rings.json`), S = 0; ours at K = 0, block2 without a momentum label.
Error against −26.64456 (block2, extrapolated). Time = elapsed time at the end of the first sweep within the target.
One block2 line = one one-way sweep; one line of ours = one round trip. Schedules: block2 as in
`b2_su2_bench.py` (bond 100, 100, 400, 400, then M; noise 1e-4 ×4, 1e-5 ×4, then 0); ours as in
`su2_dmrg.ground_state` (two warm-up round trips at D/4, D/2, then expansion 1e-2 … 1e-6 and two closing round trips).

Code (in `ed-compiler/explore/dmrg/`): `su2_split.py` (per-sweep time split into solves / moves / environments),
`su2_gemm.py` (the one change: every contraction of an operator pair with a block as chained matrix products through
BLAS, the way block2's `OperatorFunctions::tensor_product_multiply` → `GMatrixFunctions::rotate` does it, instead of
numpy's one-pass `einsum`), `su2_gemm_check.py` (exact checks with the change: 15, 18, 20 spins, largest difference
5.3e-11). `table.py` builds the tables from the logs.

## Same machine, one thread (Mac, Apple M6) — `mac_t1.log`, `mac_*_t1.json`
| run | to 1e-3 | to 3e-4 | to 1e-4 | sweeps to 1e-4 (mean time each) | whole run | final error |
|---|---|---|---|---|---|---|
| block2 SU(2), M = 500 | 42 s | 63 s | – | – | 124 s (13 one-way) | 1.6e-04 |
| block2 SU(2), M = 700 | 54 s | 113 s | 113 s | 6 one-way (19 s) | 238 s (12 one-way) | 5.6e-05 |
| (j, k), 300, changed kernel | 68 s | 74 s | – | – | 92 s (11 round trips) | 1.8e-04 |
| (j, k), 450, changed kernel | 84 s | 84 s | 93 s | 5 round trips (19 s) | 119 s (11 round trips) | 5.5e-05 |
| (j, k), 600, changed kernel | 74 s | 100 s | 108 s | 5 round trips (22 s) | 158 s (11 round trips) | 2.3e-05 |

Before the change (same Mac, one thread, `su2_split.py`): 150 multiplets 198 s → 57 s; 300 multiplets 1337 s → 92 s.
Final energies at 300: −26.6443776 (original) and −26.6443766 (changed); on the cluster −26.6443778 and
−26.6443780. The two kernels give the same numbers to 1e-14 until the first sweep that truncates; after that rounding
differences change which states the expansion keeps, and the runs differ by up to 2e-5 in the middle of the schedule
(150 multiplets), less at the end. In the original 86 % of the time was in `einsum` (profile of the 150 run).

## Cluster, 8 cores (Xeon Gold 6548Y+) — a test run (node-002), 4680592 (node-004)
| run | to 1e-3 | to 3e-4 | to 1e-4 | sweeps to 1e-4 (mean time each) | whole run | final error |
|---|---|---|---|---|---|---|
| block2 SU(2), M = 500, 8 threads (node-002) | 77 s | 116 s | – | – | 216 s (13 one-way) | 1.6e-04 |
| block2 SU(2), M = 700, 8 threads (node-002) | 105 s | 179 s | 179 s | 6 one-way (30 s) | 332 s (12 one-way) | 5.6e-05 |
| block2 SU(2), M = 700, 8 threads (node-004) | 93 s | 167 s | 167 s | 6 one-way (28 s) | 329 s (12 one-way) | 5.6e-05 |
| (j, k), 300, original kernel, 8 BLAS threads (node-002) | 604 s | 975 s | – | – | 2407 s (11 round trips) | 1.8e-04 |
| (j, k), 300, changed kernel, 8 BLAS threads (node-004) | 164 s | 194 s | – | – | 243 s (11 round trips) | 1.8e-04 |
| (j, k), 450, changed kernel, 8 BLAS threads (node-004) | 221 s | 221 s | 258 s | 5 round trips (52 s) | 332 s (11 round trips) | 5.5e-05 |
| (j, k), 450, changed kernel, 1 BLAS thread (node-004) | 220 s | 220 s | 251 s | 5 round trips (50 s) | 321 s (11 round trips) | 5.4e-05 |
| (j, k), 600, changed kernel, 8 BLAS threads (node-004) | 317 s | 317 s | 373 s | 5 round trips (75 s) | 510 s (11 round trips) | 2.3e-05 |
Job 4680484 was cancelled after its first three runs (the original kernel at 450 multiplets would have taken hours).

## Reading
- The gap was time per sweep, not the number of sweeps: block2 reaches 1e-4 in 3 round trips, ours in 5, but after the
  change a round trip of ours costs about as much as one of block2's at the same accuracy on one thread.
- One thread, same machine: level (to 1e-4 ours 93 s, block2 113 s; to 3e-4 block2 63 s, ours 74 s). Ours needs 450
  multiplets where block2 needs 700 for the same final error, and less memory (peak RSS on the cluster 0.53 GiB at 450
  against 1.2 GiB for block2 at M = 700).
- 8 cores on the cluster: block2 leads by 1.4–1.7× (to 1e-4: 167–179 s against 251–258 s). Ours does not use the cores
  (1 and 8 BLAS threads give the same times): what is left is the Python loop over blocks, which the Xeon runs about
  2.5× slower than the Mac. Two warm-up round trips are 40 of the 93 s on the Mac.
- Not done: the same with a compiled block loop; a shorter warm-up; the triplet (S = 1, where SU(2) labels lose most of
  their advantage).
