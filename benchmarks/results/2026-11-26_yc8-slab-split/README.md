Copy of research/(internal) (copied 2026-11-30; the original is not maintained here)

# YC8 single-slab segment timing (2026-11-26)

Input: YC8 56 spins, nup=28, K=0, D=2400, seed 0, the same as acceptance a test run / 4716547. The engine is the `gpu3e_accept/clean` copy of ed-compiler `5af17cc`; the 6 engine files were checked one by one against sha256. The timing variant `1slabsplit` comes from the attachment `yc8_slab_split.zip` (SHA256SUMS all OK). Separate the cluster directory: `edc/yc8_slab_split_20261126/yc8_slab_split/`.

## 4716942: one cold and one warm run (`warm.json`, `assessment.json`)

<node>. Warm run full round 100.0 s, slab 39.06 s, of which left 18.09, right 19.63, hr 1.34. Ring-band share 93.0%; the ratios for the six layer-and-direction combinations are 1.69–1.92. Energy, true residual, number of products and trajectory all agree with the reference. **The verdict stays a fail under the original rule**: `timing_window` requires 39.20 ± 0.05 s, the measurement is off by 0.14 s, the assessment script exited with code 1, and Slurm recorded FAILED.

## 4716960: same-card pairs (`pair_4716960/`)

<node>, GPU UUID `GPU-a9bd1624-eefa-0d22-b122-6bbfdb42811c`. Both variants were warmed up first, then 3 pairs were run in the order A B, B A, A B, each run as a separate process. The criteria were written into `pair_assess.py` before the runs:
- energy, true residual, number of products and per-sweep trajectory agree with 4716533;
- the three-segment timing reconciles to within < 1e-6 s;
- the median absolute relative slab difference over the pairs is ≤ 1%.

The job's own assessment step failed because a wildcard matched an empty output file. After correcting the wildcard (`pair[0-9]_*.json`), the assessment was rerun on the same set of JSON files.

| Pair | Order | slab 1slab | slab split | Difference | Relative difference | Full round 1slab / split | Process wall clock 1slab / split |
|---|---|---|---|---|---|---|---|
| 1 | 1slab → split | 39.199 s | 39.205 s | +0.006 s | +0.015% | 100.63 / 99.98 s | 103.86 / 103.28 s |
| 2 | split → 1slab | 39.199 s | 39.204 s | +0.005 s | +0.013% | 100.19 / 100.27 s | 103.45 / 103.58 s |
| 3 | 1slab → split | 39.201 s | 39.216 s | +0.015 s | +0.038% | 100.33 / 100.90 s | 103.66 / 104.16 s |

Median 0.014%, all 6 runs agree with the reference, the three-segment reconciliation passes: **pass**.

Hot spots (average over the 3 timing-variant runs):

| Layer | Calls | Left build s | Per output | Vs traffic model | Right build s | Per output | Vs traffic model |
|---|---|---|---|---|---|---|---|
| 2 | 517 | 4.327 | 1.969e-11 | 1.69 | 4.918 | 2.238e-11 | 1.92 |
| 4 | 863 | 8.711 | 2.057e-11 | 1.81 | 9.224 | 2.178e-11 | 1.91 |
| 6 | 554 | 4.429 | 2.007e-11 | 1.50 | 4.855 | 2.200e-11 | 1.65 |

Ring-band share 93.0%. The ratio for the left side of layer 6 is 1.50 in this job and 1.71 in 4716942. This ratio depends on the bandwidth measured by `copy_out` on the same layer; the expected gain for this layer is the least certain.

Next step: the lookup-table experiment has been handed to Codex, to be implemented on ed-compiler branch `slab-lookup`, adding only an optional class and not changing the default.
