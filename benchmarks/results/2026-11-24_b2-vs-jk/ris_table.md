Copy of research/(internal) (copied 2026-11-30; the original is not maintained here)

| run | to 1e-3 | to 3e-4 | to 1e-4 | sweeps to 1e-4 (mean time each) | whole run | final error |
|---|---|---|---|---|---|---|
| block2 SU(2), M = 500, 8 threads (node-002) | 77 s | 116 s | – | – | 216 s (13 one-way) | 1.6e-04 |
| block2 SU(2), M = 700, 8 threads (node-002) | 105 s | 179 s | 179 s | 6 one-way (30 s) | 332 s (12 one-way) | 5.6e-05 |
| block2 SU(2), M = 700, 8 threads (node-004) | 93 s | 167 s | 167 s | 6 one-way (28 s) | 329 s (12 one-way) | 5.6e-05 |
| (j, k), 300, changed kernel, 8 BLAS threads (node-004) | 164 s | 194 s | – | – | 243 s (11 round trips) | 1.8e-04 |
| (j, k), 450, changed kernel, 8 BLAS threads (node-004) | 221 s | 221 s | 258 s | 5 round trips (52 s) | 332 s (11 round trips) | 5.5e-05 |
| (j, k), 450, changed kernel, 1 BLAS thread (node-004) | 220 s | 220 s | 251 s | 5 round trips (50 s) | 321 s (11 round trips) | 5.4e-05 |
| (j, k), 600, changed kernel, 8 BLAS threads (node-004) | 317 s | 317 s | 373 s | 5 round trips (75 s) | 510 s (11 round trips) | 2.3e-05 |
| (j, k), 300, original (node-002; run still going) | 604 s | 975 s | – | – | 1627 s (8 round trips) | 1.9e-04 |
