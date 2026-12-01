# Summer methods against ed-compiler, 24-spin kagome YC6 cylinder (bonds_24.txt), 2 S_z = 0

Reference: SciPy eigsh (tol = 0) E = -10.867449539685.

## ED, one CPU thread

| route | symmetry | dimension | build | one H v | ground state (H v count) | build + ground state | E - reference |
|---|---|---|---|---|---|---|---|
| SciPy CSR + eigsh | S_z (U(1)) only | 2,704,156 | 7.44 s (basis 1.88; matrix 716 MiB) | 58.7 ms | 68.3 s (579) | 75.7 s | 0 |
| ed-compiler, on the fly | S_z (U(1)) only | 2,704,156 | 0.28 s (compilation 0.27) | 87.9 ms | 10.8 s (112) | 11.0 s | +2.0e-11 |
| ed-compiler, stored connections | S_z (U(1)) only | 2,704,156 | 0.11 s (compilation 0.01; table 247 MiB) | 42.5 ms | 5.7 s (112) | 5.8 s | +2.0e-11 |
| ed-compiler, momentum, all three K | S_z + translation (Z_3), complex | 901,432 / 901,362 / 901,362 | 0.64 s | 66.2 / 66.1 / 66.2 ms | 19.8 s (274) | 20.5 s | +9.4e-12 |
| ed-compiler, momentum, K = 0 only | same | 901,432 | 0.22 s | 66.2 ms | 7.1 s (98) | 7.3 s | +9.4e-12 |

## DMRG, eight CPU threads: first sweep within the error (seconds from start, sweep number)

| code | bond dimension | error 1e-04 | error 1e-06 | error 1e-08 | final error | sweeps run |
|---|---|---|---|---|---|---|
| TeNPy two-site | 300 | 7.3 s (5) | – | – | 2.4e-05 | 25 |
| TeNPy two-site | 600 | 7.3 s (5) | 35.1 s (9) | – | 6.4e-07 | 25 |
| TeNPy two-site | 1200 | 7.5 s (5) | 42.3 s (9) | 95.9 s (12) | 6.5e-09 | 23 |
| ours, K = 0 | 300 | 1.1 s (3) | 1.6 s (8) | – | 7.3e-07 | 11 |
| ours, K = 0 | 600 | 1.3 s (2) | 2.6 s (5) | 4.6 s (10) | 2.2e-10 | 11 |
| ours, K = 0 | 1200 | 1.7 s (2) | 2.2 s (3) | 5.1 s (10) | 3.3e-11 | 11 |

Ours, D = 600: lowest energy per K K=0: -10.8674495395 (4.8 s), K=1: -10.7874851842 (4.4 s), K=2: -10.7874851842 (4.4 s); all three K 13.6 s

Ours, D = 1200: lowest energy per K K=0: -10.8674495397 (5.3 s), K=1: -10.7874851843 (4.8 s), K=2: -10.7874851844 (4.6 s); all three K 14.7 s

## Products of eigsh at looser tolerances (same matrix, counted on the Mac; counts do not depend on the machine)

| eigsh tol | H v | E − reference |
|---|---|---|
| 0 (default) | 544 (579 on the Xeon run) | −1e-14 |
| 1e-12 | 417 | −2e-14 |
| 1e-10 | 345 | +2e-15 |
| 1e-8 | 273 | −2e-14 |

eigsh (implicitly restarted Lanczos, 20 vectors) needs 273 products even at tol 1e-8; the ed-compiler Lanczos (plain
Lanczos, stop when the lowest Ritz value changes by < 1e-12) needs 112 for an error of 2e-11.  With 273 products at
58.7 ms the SciPy solve would take about 16 s on the Xeon instead of 68 s.

## Conditions

<node>, Xeon Gold 6548Y+, whole node (a test run ED, 4685299 DMRG).  ED: core 0, 1 thread.  DMRG: cores 0-7;
TeNPy 1.1.1 with numpy's OpenBLAS on 8 threads; ours 8 OpenMP threads, BLAS on 1 thread.  TeNPy: two-site, mixer,
bond dimensions 64, 64, 128, 128, 256, 256, 512, 512, then chi_max; Néel start.  Ours: standard schedule (two warm-up
sweeps at D/4 and D/2, nine at D), random start.  chi (TeNPy) counts states on a bond between two spins; D (ours) counts
states on a bond between two layers (rings of 6 and layers of 3 spins); the numbers are run parameters, not equal
accuracies.  Times from the start of the process minus imports (model and MPO construction included).
