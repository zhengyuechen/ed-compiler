Copy of research/(internal) (copied 2026-11-30; the original is not maintained here)

# CPU engine against GPU v3 at three levels, same saved input (YC6, 7 rings, 60 spins, K = 0, FP64)

CPU: 32 library threads on a whole 64-core node, BLAS on one thread.  GPU: one H100, 4 CPU cores.  Ratio = CPU time / GPU time.

## D = 1200, S_z = 0

State: two warm-up sweeps and 3 at D with gpu-v3, E = -26.6438425725, largest bond 1200; 13 layers; the last sweep before the state was saved: 491 products in 4.16 s.
Device product against host product on the GPU node, every layer: largest |w_device − w_host| / |w_host| = 6.4e-15.
CPU node against GPU node, every layer: largest difference of v·Hv 3.4e-13, of z·Hv / |Hv| 5.3e-15 (z a fixed random vector).

| level | CPU | H100 | ratio |
|---|---|---|---|
| 1. one product, largest tensor (layer 4, 4,855,332 numbers) | 74.64 ms | 6.37 ms | 11.7x |
| 1. one product of every layer, summed | 279.20 ms | 48.66 ms | 5.7x |
| 1. matrix-product throughput over those products (60.9 GFLOP of work) | 218 GFLOP/s | 1252 GFLOP/s | |
| 2. the solve of every layer, summed (292 / 292 products) | 49.81 s | 1.75 s | 28.4x |
| 3. expansion sweep, whole (417 / 421 products) | 91.65 s | 3.80 s | 24.1x |
| 3. expansion sweep, solves | 86.48 s (94 %) | 2.69 s (71 %) | 32.1x |
| 3. expansion sweep, moves | 4.17 s (5 %) | 0.93 s (24 %) | 4.5x |
| 3. expansion sweep, environments | 0.80 s (1 %) | 0.18 s (5 %) | 4.4x |
| 3. expansion sweep, energy | -26.6443524296 | -26.6443524261 | -3.5e-09 |
| 3. closing sweep, whole (646 / 648 products) | 114.40 s | 4.58 s | 25.0x |
| 3. closing sweep, solves | 110.61 s (97 %) | 3.61 s (79 %) | 30.6x |
| 3. closing sweep, moves | 2.82 s (2 %) | 0.80 s (17 %) | 3.5x |
| 3. closing sweep, environments | 0.75 s (1 %) | 0.17 s (4 %) | 4.5x |
| 3. closing sweep, energy | -26.6444272552 | -26.6444274805 | +2.3e-07 |

Per layer (one product; work = matrix-product flops; sector = largest bond sector, in brackets the work-weighted mean):

| layer | spins | tensor | sector | work | CPU | H100 | ratio | CPU GFLOP/s | H100 GFLOP/s | solve CPU | solve H100 | ratio | products |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 6 | 654 | 16 (11) | 0.00 GFLOP | 0.09 ms | 0.73 ms | 0.1x | 1 | 0 | 0.16 ms | 2.20 ms | 0.1x | 1 / 1 |
| 1 | 3 | 32,464 | 84 (72) | 0.05 GFLOP | 0.27 ms | 1.77 ms | 0.2x | 174 | 26 | 0.48 ms | 3.79 ms | 0.1x | 1 / 1 |
| 2 | 6 | 2,127,552 | 105 (77) | 4.75 GFLOP | 24.46 ms | 3.69 ms | 6.6x | 194 | 1286 | 43.67 ms | 6.72 ms | 6.5x | 1 / 1 |
| 3 | 3 | 682,327 | 114 (95) | 2.21 GFLOP | 8.07 ms | 3.99 ms | 2.0x | 274 | 554 | 41.49 ms | 16.41 ms | 2.5x | 3 / 3 |
| 4 | 6 | 4,855,332 | 114 (89) | 14.91 GFLOP | 74.64 ms | 6.37 ms | 11.7x | 200 | 2340 | 14.38 s | 308.27 ms | 46.7x | 40 / 40 |
| 5 | 3 | 632,582 | 97 (86) | 1.91 GFLOP | 6.63 ms | 5.29 ms | 1.3x | 288 | 360 | 1.27 s | 237.32 ms | 5.3x | 40 / 40 |
| 6 | 6 | 4,798,649 | 97 (87) | 14.48 GFLOP | 62.53 ms | 6.65 ms | 9.4x | 232 | 2179 | 13.61 s | 320.69 ms | 42.4x | 40 / 40 |
| 7 | 3 | 640,324 | 99 (86) | 1.93 GFLOP | 6.64 ms | 4.51 ms | 1.5x | 291 | 429 | 1.26 s | 205.15 ms | 6.1x | 40 / 40 |
| 8 | 6 | 4,755,876 | 99 (84) | 14.04 GFLOP | 64.38 ms | 5.73 ms | 11.2x | 218 | 2449 | 13.57 s | 287.07 ms | 47.3x | 40 / 40 |
| 9 | 3 | 649,067 | 100 (87) | 1.98 GFLOP | 6.76 ms | 3.66 ms | 1.8x | 293 | 541 | 1.28 s | 174.06 ms | 7.3x | 40 / 40 |
| 10 | 6 | 2,115,430 | 100 (74) | 4.65 GFLOP | 24.46 ms | 3.57 ms | 6.9x | 190 | 1303 | 4.36 s | 176.69 ms | 24.7x | 40 / 40 |
| 11 | 3 | 16,220 | 42 (34) | 0.01 GFLOP | 0.18 ms | 1.90 ms | 0.1x | 68 | 7 | 1.59 ms | 13.12 ms | 0.1x | 5 / 5 |
| 12 | 6 | 312 | 8 (5) | 0.00 GFLOP | 0.09 ms | 0.77 ms | 0.1x | 0 | 0 | 0.15 ms | 2.13 ms | 0.1x | 1 / 1 |

H100, one product of every layer, by part: gemm 40.05 ms (81 %), slab 7.36 ms (15 %), layout 0.93 ms (2 %), copy 0.83 ms (2 %), upload 0.00 ms (0 %).

CPU threads, one product of every layer, summed: 1 threads 1.53 s (40 GFLOP/s); 8 threads 399.02 ms (153 GFLOP/s); 32 threads 279.20 ms (218 GFLOP/s); 64 threads 272.59 ms (224 GFLOP/s).

## D = 1200, S_z = 1

State: two warm-up sweeps and 3 at D with gpu-v3, E = -26.5058454108, largest bond 1200; 13 layers; the last sweep before the state was saved: 527 products in 4.29 s.
Device product against host product on the GPU node, every layer: largest |w_device − w_host| / |w_host| = 3.5e-15.
CPU node against GPU node, every layer: largest difference of v·Hv 1.8e-13, of z·Hv / |Hv| 5.9e-15 (z a fixed random vector).

| level | CPU | H100 | ratio |
|---|---|---|---|
| 1. one product, largest tensor (layer 8, 4,919,706 numbers) | 63.25 ms | 5.47 ms | 11.6x |
| 1. one product of every layer, summed | 287.28 ms | 45.77 ms | 6.3x |
| 1. matrix-product throughput over those products (63.0 GFLOP of work) | 219 GFLOP/s | 1377 GFLOP/s | |
| 2. the solve of every layer, summed (308 / 308 products) | 50.93 s | 1.68 s | 30.3x |
| 3. expansion sweep, whole (489 / 491 products) | 102.88 s | 3.85 s | 26.7x |
| 3. expansion sweep, solves | 97.51 s (95 %) | 2.74 s (71 %) | 35.5x |
| 3. expansion sweep, moves | 4.37 s (4 %) | 0.94 s (25 %) | 4.6x |
| 3. expansion sweep, environments | 0.79 s (1 %) | 0.16 s (4 %) | 4.9x |
| 3. expansion sweep, energy | -26.5081791586 | -26.5081758500 | -3.3e-06 |
| 3. closing sweep, whole (718 / 696 products) | 120.86 s | 4.19 s | 28.9x |
| 3. closing sweep, solves | 116.93 s (97 %) | 3.28 s (78 %) | 35.6x |
| 3. closing sweep, moves | 2.95 s (2 %) | 0.76 s (18 %) | 3.9x |
| 3. closing sweep, environments | 0.74 s (1 %) | 0.14 s (3 %) | 5.3x |
| 3. closing sweep, energy | -26.5084655023 | -26.5084626932 | -2.8e-06 |

Per layer (one product; work = matrix-product flops; sector = largest bond sector, in brackets the work-weighted mean):

| layer | spins | tensor | sector | work | CPU | H100 | ratio | CPU GFLOP/s | H100 GFLOP/s | solve CPU | solve H100 | ratio | products |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 6 | 654 | 16 (11) | 0.00 GFLOP | 0.09 ms | 0.72 ms | 0.1x | 1 | 0 | 0.16 ms | 2.12 ms | 0.1x | 1 / 1 |
| 1 | 3 | 32,464 | 84 (72) | 0.05 GFLOP | 0.27 ms | 1.74 ms | 0.2x | 171 | 27 | 0.50 ms | 3.62 ms | 0.1x | 1 / 1 |
| 2 | 6 | 2,145,760 | 114 (80) | 4.88 GFLOP | 25.50 ms | 3.66 ms | 7.0x | 191 | 1332 | 44.86 ms | 6.64 ms | 6.8x | 1 / 1 |
| 3 | 3 | 691,839 | 114 (97) | 2.27 GFLOP | 8.34 ms | 3.90 ms | 2.1x | 273 | 584 | 60.20 ms | 20.82 ms | 2.9x | 4 / 4 |
| 4 | 6 | 4,902,784 | 110 (90) | 15.25 GFLOP | 71.78 ms | 6.12 ms | 11.7x | 212 | 2493 | 14.22 s | 301.48 ms | 47.2x | 40 / 40 |
| 5 | 3 | 652,803 | 99 (88) | 2.01 GFLOP | 6.89 ms | 4.57 ms | 1.5x | 292 | 439 | 1.30 s | 209.31 ms | 6.2x | 40 / 40 |
| 6 | 6 | 4,896,873 | 99 (87) | 14.89 GFLOP | 72.64 ms | 5.80 ms | 12.5x | 205 | 2570 | 14.36 s | 286.49 ms | 50.1x | 40 / 40 |
| 7 | 3 | 656,666 | 100 (87) | 2.02 GFLOP | 6.79 ms | 4.12 ms | 1.6x | 297 | 489 | 1.31 s | 190.46 ms | 6.9x | 40 / 40 |
| 8 | 6 | 4,919,706 | 100 (87) | 14.99 GFLOP | 63.25 ms | 5.47 ms | 11.6x | 237 | 2742 | 13.92 s | 272.64 ms | 51.0x | 40 / 40 |
| 9 | 3 | 659,093 | 104 (88) | 2.04 GFLOP | 7.01 ms | 3.54 ms | 2.0x | 290 | 575 | 1.33 s | 165.32 ms | 8.0x | 40 / 40 |
| 10 | 6 | 2,108,256 | 104 (74) | 4.63 GFLOP | 24.44 ms | 3.51 ms | 7.0x | 189 | 1316 | 4.38 s | 171.86 ms | 25.5x | 40 / 40 |
| 11 | 3 | 16,220 | 42 (34) | 0.01 GFLOP | 0.18 ms | 1.87 ms | 0.1x | 69 | 7 | 7.57 ms | 44.54 ms | 0.2x | 19 / 19 |
| 12 | 6 | 312 | 8 (5) | 0.00 GFLOP | 0.09 ms | 0.75 ms | 0.1x | 0 | 0 | 0.26 ms | 3.22 ms | 0.1x | 2 / 2 |

H100, one product of every layer, by part: gemm 36.84 ms (80 %), slab 7.46 ms (16 %), layout 0.93 ms (2 %), copy 0.80 ms (2 %), upload 0.00 ms (0 %).

## D = 2400, S_z = 0

State: two warm-up sweeps and 3 at D with gpu-v3, E = -26.6444587067, largest bond 2400; 13 layers; the last sweep before the state was saved: 489 products in 7.38 s.
Device product against host product on the GPU node, every layer: largest |w_device − w_host| / |w_host| = 1.1e-13.
CPU node against GPU node, every layer: largest difference of v·Hv 5.9e-12, of z·Hv / |Hv| 1.7e-13 (z a fixed random vector).

| level | CPU | H100 | ratio |
|---|---|---|---|
| 1. one product, largest tensor (layer 4, 19,261,761 numbers) | 368.52 ms | 14.02 ms | 26.3x |
| 1. one product of every layer, summed | 1.25 s | 75.03 ms | 16.7x |
| 1. matrix-product throughput over those products (399.8 GFLOP of work) | 319 GFLOP/s | 5328 GFLOP/s | |
| 2. the solve of every layer, summed (216 / 216 products) | 131.33 s | 2.16 s | 60.8x |
| 3. expansion sweep, whole (156 / 153 products) | 159.06 s | 4.86 s | 32.7x |
| 3. expansion sweep, solves | 137.72 s (87 %) | 2.09 s (43 %) | 66.0x |
| 3. expansion sweep, moves | 17.40 s (11 %) | 2.56 s (53 %) | 6.8x |
| 3. expansion sweep, environments | 3.34 s (2 %) | 0.21 s (4 %) | 15.8x |
| 3. expansion sweep, energy | -26.6445172380 | -26.6445169187 | -3.2e-07 |
| 3. closing sweep, whole (589 / 590 products) | 464.84 s | 8.63 s | 53.9x |
| 3. closing sweep, solves | 448.02 s (96 %) | 6.57 s (76 %) | 68.2x |
| 3. closing sweep, moves | 12.95 s (3 %) | 1.85 s (21 %) | 7.0x |
| 3. closing sweep, environments | 3.23 s (1 %) | 0.20 s (2 %) | 15.8x |
| 3. closing sweep, energy | -26.6445411588 | -26.6445410963 | -6.3e-08 |

Per layer (one product; work = matrix-product flops; sector = largest bond sector, in brackets the work-weighted mean):

| layer | spins | tensor | sector | work | CPU | H100 | ratio | CPU GFLOP/s | H100 GFLOP/s | solve CPU | solve H100 | ratio | products |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 6 | 654 | 16 (11) | 0.00 GFLOP | 0.09 ms | 0.73 ms | 0.1x | 1 | 0 | 0.16 ms | 2.10 ms | 0.1x | 1 / 1 |
| 1 | 3 | 32,464 | 84 (72) | 0.05 GFLOP | 0.27 ms | 1.78 ms | 0.1x | 175 | 26 | 0.49 ms | 3.66 ms | 0.1x | 1 / 1 |
| 2 | 6 | 4,259,587 | 210 (162) | 16.22 GFLOP | 59.39 ms | 4.40 ms | 13.5x | 273 | 3688 | 104.67 ms | 7.65 ms | 13.7x | 1 / 1 |
| 3 | 3 | 2,663,633 | 215 (185) | 16.83 GFLOP | 47.28 ms | 4.69 ms | 10.1x | 356 | 3589 | 218.73 ms | 18.95 ms | 11.5x | 3 / 3 |
| 4 | 6 | 19,261,761 | 215 (177) | 117.41 GFLOP | 368.52 ms | 14.02 ms | 26.3x | 319 | 8375 | 2.71 s | 68.02 ms | 39.9x | 4 / 4 |
| 5 | 3 | 2,561,325 | 208 (178) | 15.79 GFLOP | 43.48 ms | 6.61 ms | 6.6x | 363 | 2388 | 1.07 s | 90.96 ms | 11.7x | 12 / 12 |
| 6 | 6 | 16,964,820 | 198 (159) | 93.43 GFLOP | 280.25 ms | 13.41 ms | 20.9x | 333 | 6966 | 53.28 s | 678.07 ms | 78.6x | 40 / 40 |
| 7 | 3 | 2,046,879 | 147 (138) | 10.18 GFLOP | 26.47 ms | 5.47 ms | 4.8x | 385 | 1863 | 4.49 s | 251.74 ms | 17.8x | 40 / 40 |
| 8 | 6 | 17,484,237 | 214 (163) | 98.07 GFLOP | 325.98 ms | 12.53 ms | 26.0x | 301 | 7830 | 55.87 s | 646.94 ms | 86.4x | 40 / 40 |
| 9 | 3 | 2,625,300 | 214 (182) | 16.44 GFLOP | 44.24 ms | 4.34 ms | 10.2x | 372 | 3792 | 6.73 s | 211.51 ms | 31.8x | 40 / 40 |
| 10 | 6 | 4,164,185 | 198 (153) | 15.35 GFLOP | 58.38 ms | 4.38 ms | 13.3x | 263 | 3500 | 6.86 s | 173.50 ms | 39.5x | 32 / 32 |
| 11 | 3 | 16,220 | 42 (34) | 0.01 GFLOP | 0.19 ms | 1.90 ms | 0.1x | 66 | 6 | 0.33 ms | 3.81 ms | 0.1x | 1 / 1 |
| 12 | 6 | 312 | 8 (5) | 0.00 GFLOP | 0.09 ms | 0.77 ms | 0.1x | 0 | 0 | 0.15 ms | 2.13 ms | 0.1x | 1 / 1 |

H100, one product of every layer, by part: gemm 48.91 ms (65 %), slab 22.78 ms (30 %), layout 2.03 ms (3 %), copy 1.62 ms (2 %), upload 0.00 ms (0 %).

CPU threads, one product of every layer, summed: 1 threads 7.91 s (51 GFLOP/s); 8 threads 1.74 s (230 GFLOP/s); 32 threads 1.25 s (319 GFLOP/s); 64 threads 1.20 s (332 GFLOP/s).

## D = 2400, S_z = 1

State: two warm-up sweeps and 3 at D with gpu-v3, E = -26.5083410944, largest bond 2400; 13 layers; the last sweep before the state was saved: 519 products in 7.64 s.
Device product against host product on the GPU node, every layer: largest |w_device − w_host| / |w_host| = 5.4e-14.
CPU node against GPU node, every layer: largest difference of v·Hv 2.9e-12, of z·Hv / |Hv| 3.5e-14 (z a fixed random vector).

| level | CPU | H100 | ratio |
|---|---|---|---|
| 1. one product, largest tensor (layer 4, 19,514,474 numbers) | 374.30 ms | 14.47 ms | 25.9x |
| 1. one product of every layer, summed | 1.27 s | 75.86 ms | 16.8x |
| 1. matrix-product throughput over those products (409.6 GFLOP of work) | 322 GFLOP/s | 5400 GFLOP/s | |
| 2. the solve of every layer, summed (299 / 299 products) | 203.62 s | 3.15 s | 64.6x |
| 3. expansion sweep, whole (376 / 368 products) | 373.46 s | 7.73 s | 48.3x |
| 3. expansion sweep, solves | 351.74 s (94 %) | 5.12 s (66 %) | 68.7x |
| 3. expansion sweep, moves | 17.70 s (5 %) | 2.40 s (31 %) | 7.4x |
| 3. expansion sweep, environments | 3.36 s (1 %) | 0.21 s (3 %) | 16.0x |
| 3. expansion sweep, energy | -26.5087581972 | -26.5087576276 | -5.7e-07 |
| 3. closing sweep, whole (653 / 639 products) | 485.53 s | 8.91 s | 54.5x |
| 3. closing sweep, solves | 468.22 s (96 %) | 6.83 s (77 %) | 68.5x |
| 3. closing sweep, moves | 13.33 s (3 %) | 1.87 s (21 %) | 7.1x |
| 3. closing sweep, environments | 3.32 s (1 %) | 0.21 s (2 %) | 16.1x |
| 3. closing sweep, energy | -26.5088379859 | -26.5088375556 | -4.3e-07 |

Per layer (one product; work = matrix-product flops; sector = largest bond sector, in brackets the work-weighted mean):

| layer | spins | tensor | sector | work | CPU | H100 | ratio | CPU GFLOP/s | H100 GFLOP/s | solve CPU | solve H100 | ratio | products |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 6 | 654 | 16 (11) | 0.00 GFLOP | 0.09 ms | 0.73 ms | 0.1x | 1 | 0 | 0.17 ms | 2.10 ms | 0.1x | 1 / 1 |
| 1 | 3 | 32,464 | 84 (72) | 0.05 GFLOP | 0.27 ms | 1.76 ms | 0.2x | 171 | 26 | 0.58 ms | 3.69 ms | 0.2x | 1 / 1 |
| 2 | 6 | 4,207,924 | 216 (160) | 15.88 GFLOP | 56.88 ms | 4.41 ms | 12.9x | 279 | 3600 | 104.98 ms | 7.70 ms | 13.6x | 1 / 1 |
| 3 | 3 | 2,656,506 | 216 (186) | 16.90 GFLOP | 46.38 ms | 4.68 ms | 9.9x | 364 | 3615 | 218.47 ms | 18.71 ms | 11.7x | 3 / 3 |
| 4 | 6 | 19,514,474 | 212 (182) | 121.60 GFLOP | 374.30 ms | 14.47 ms | 25.9x | 325 | 8403 | 63.27 s | 742.42 ms | 85.2x | 40 / 40 |
| 5 | 3 | 2,550,094 | 200 (175) | 15.57 GFLOP | 42.53 ms | 6.58 ms | 6.5x | 366 | 2365 | 5.82 s | 303.37 ms | 19.2x | 40 / 40 |
| 6 | 6 | 17,124,145 | 194 (154) | 93.05 GFLOP | 294.70 ms | 13.53 ms | 21.8x | 316 | 6877 | 53.90 s | 686.87 ms | 78.5x | 40 / 40 |
| 7 | 3 | 2,135,753 | 147 (140) | 10.80 GFLOP | 27.25 ms | 5.41 ms | 5.0x | 396 | 1997 | 4.75 s | 250.08 ms | 19.0x | 40 / 40 |
| 8 | 6 | 18,095,271 | 211 (165) | 103.35 GFLOP | 319.72 ms | 13.01 ms | 24.6x | 323 | 7946 | 58.04 s | 675.57 ms | 85.9x | 40 / 40 |
| 9 | 3 | 2,688,759 | 211 (182) | 16.99 GFLOP | 47.80 ms | 4.28 ms | 11.2x | 355 | 3973 | 7.01 s | 206.69 ms | 33.9x | 40 / 40 |
| 10 | 6 | 4,186,401 | 201 (151) | 15.43 GFLOP | 61.52 ms | 4.34 ms | 14.2x | 251 | 3555 | 10.51 s | 222.34 ms | 47.3x | 40 / 40 |
| 11 | 3 | 16,220 | 42 (34) | 0.01 GFLOP | 0.19 ms | 1.90 ms | 0.1x | 65 | 7 | 4.21 ms | 29.06 ms | 0.1x | 12 / 12 |
| 12 | 6 | 312 | 8 (5) | 0.00 GFLOP | 0.09 ms | 0.77 ms | 0.1x | 0 | 0 | 0.15 ms | 2.14 ms | 0.1x | 1 / 1 |

H100, one product of every layer, by part: gemm 49.21 ms (65 %), slab 23.30 ms (31 %), layout 2.06 ms (3 %), copy 1.63 ms (2 %), upload 0.00 ms (0 %).

## Corrected CPU baseline (host2.py: Lanczos orthogonalisation in matrix form, numpy BLAS on 1 thread; same files, same node)

| case | solve of every layer: CPU before / after / H100 | ratio after | expansion sweep: before / after / H100 | ratio after | closing sweep: before / after / H100 | ratio after |
|---|---|---|---|---|---|---|
| D1200_Sz0 | 49.8 / 27.0 / 1.75 s | 15.4x | 91.6 / 52.4 / 3.80 s | 13.8x | 114.4 / 64.6 / 4.58 s | 14.1x |
| D1200_Sz1 | 50.9 / 27.9 / 1.68 s | 16.6x | 102.9 / 58.6 / 3.85 s | 15.2x | 120.9 / 68.9 / 4.19 s | 16.4x |
| D2400_Sz0 | 131.3 / 76.2 / 2.16 s | 35.3x | 159.1 / 106.5 / 4.86 s | 21.9x | 464.8 / 263.2 / 8.63 s | 30.5x |
| D2400_Sz1 | 203.6 / 109.5 / 3.15 s | 34.7x | 373.5 / 212.5 / 7.73 s | 27.5x | 485.5 / 271.9 / 8.91 s | 30.5x |

D1200_Sz0: energy after the expansion / closing sweep, original minus corrected CPU engine: 1e-14 / 2e-10 (products 417/417, 646/647).
D1200_Sz1: energy after the expansion / closing sweep, original minus corrected CPU engine: 1e-12 / 6e-09 (products 489/489, 718/714).
D2400_Sz0: energy after the expansion / closing sweep, original minus corrected CPU engine: 4e-15 / 6e-11 (products 156/156, 589/590).
D2400_Sz1: energy after the expansion / closing sweep, original minus corrected CPU engine: 7e-08 / 2e-08 (products 376/374, 653/651).
(Same arithmetic up to rounding; where a solve stops one step earlier or later the products differ by a few and the energies by up to 1e-7.)

