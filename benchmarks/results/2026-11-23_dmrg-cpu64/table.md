Copy of research/(internal) (copied 2026-11-30; the original is not maintained here)

# 64-core CPU comparison, 60-spin YC6 (7 rings, 114 bonds) — complete (2026-11-23 23:35); new table with engine 5bcfef1 added 2026-11-24

Reference energies for both codes: singlet −26.64456 (block2 SU(2), extrapolated); triplet −26.50886226 (lowest S_z = 1
energy of any run so far, GPU v3 at D = 2400; not an independent reference). Time = cumulative wall time at the end of
the first sweep within the target. D (states, labels (S_z, k)) and M (SU(2) multiplets) are run parameters only.

## New table (2026-11-24, a test run): our CPU engine at commit 5bcfef1 against the same block2 numbers
Commit 5bcfef1 changes one thing in our engine: the layer solve re-orthogonalises the Krylov vectors with two matrix-vector
products instead of one dot product and one update per vector. Job 4680951 ran on <node> (the node of
a test run), whole node, 32 library threads (pilot at D = 600 singlet, wall with process start: 8 / 32 / 64 cores 92 / 84 /
95 s), BLAS on one thread, ALL D including 2400 on the whole node. block2 numbers unchanged from a test run; its two
calibration points on <node> in this job: S = 0, M = 700: 284.7 s (278.2 s), S = 1, M = 300: 285.7 s
(297.9 s), energies identical to 10 digits, so the node is the same as in 4679970 within 4 %.
| | singlet 1e-3 | singlet 3e-4 | singlet 1e-4 | triplet 1e-3 | triplet 3e-4 | triplet 1e-4 | sum 1e-3 | sum 3e-4 | sum 1e-4 |
|---|---|---|---|---|---|---|---|---|---|
| ours, engine 5bcfef1, 32 threads, whole node | 48 s (D 600) | 160 s (D 1200) | 523 s (D 2400) | 176 s (D 1200) | 695 s (D 2400) | 775 s (D 2400) | 224 s | 855 s | 1298 s |
| block2 SU(2), 64 threads | 52 s (M 300) | 89 s (M 500) | 134 s (M 700) | 1134 s (M 1000) | 2560 s (M 1400) | 3871 s (M 1400) | 1186 s | 2649 s | 4005 s |
| block2 time / our time | 1.08 | 0.56 | 0.26 | 6.4 | 3.7 | 5.0 | 5.3 | 3.1 | 3.1 |
| block2 for the singlet + ours for the triplet | | | | | | | 228 s | 784 s | 909 s |
| ours before 5bcfef1 (main table below) | 73 s | 278 s | 1012 s (b) | 294 s | 1332 s (b) | 1441 s (b) | 367 s | 1610 s | 2453 s |
Same node and threads, before / after 5bcfef1 (clean comparison of the change alone): D = 600 singlet whole run 122.9 /
82.3 s, triplet 146.2 / 95.1 s; D = 1200 singlet 487.7 / 293.3 s, triplet 526.8 / 335.9 s; one full sweep at D = 1200
52.7 / 31.5 s (singlet). At D = 2400 the old runs used 8 cores of a shared node (b), so 1012 -> 523 s and 1441 -> 775 s
mix the change with the core count. Final energies, before minus after: D = 600 −3.8e-6 / +8.4e-7, D = 1200 +9.8e-7 /
−3.1e-6, D = 2400 below 1e-8 / −6.5e-7 (S_z = 0 / 1): the two engines differ by rounding, and a solve that stops one step
earlier or later changes the path; the differences are well below the targets.
New runs (whole node, 32 threads): D = 600: −26.64390659 / −26.50725085 (82.3 / 95.1 s); D = 1200: −26.64444822 /
−26.50851546 (293.3 / 335.9 s); D = 2400: −26.64454778 / −26.50886049 (969.2 / 1217.2 s, 12.4 GiB peak RSS).

## Main table: time to an energy error (engine BEFORE 5bcfef1; kept as measured)
| | singlet 1e-3 | singlet 3e-4 | singlet 1e-4 | triplet 1e-3 | triplet 3e-4 | triplet 1e-4 | sum 1e-3 | sum 3e-4 | sum 1e-4 |
|---|---|---|---|---|---|---|---|---|---|
| ours, CPU engine | 73 s (D 600, a) | 278 s (D 1200, a) | 1012 s (D 2400, b) | 294 s (D 1200, a) | 1332 s (D 2400, b) | 1441 s (D 2400, b) | 367 s | 1610 s | 2453 s |
| block2 SU(2), 64 threads (c) | 52 s (M 300) | 89 s (M 500) | 134 s (M 700) | 1134 s (M 1000) | 2560 s (M 1400) | 3871 s (M 1400) | 1186 s | 2649 s | 4005 s |
| block2 time / our time | 0.71 | 0.32 | 0.13 | 3.9 | 1.9 | 2.7 | 3.2 | 1.6 | 1.6 |
| block2 for the singlet + ours for the triplet | | | | | | | 346 s | 1421 s | 1575 s |
(a) a test run, <node>, whole node to ourselves, the fastest configuration found there: 32 threads.
(b) a test run / 4680287, <node>, 8 cores each on a node shared with other jobs (both sectors at the same time):
    an upper estimate of what 8 cores give on an empty node; 8 cores were within 10 % of 32 at D = 600 and 1200.
(c) all block2 numbers are from a test run, <node> (same CPU model, whole node).
Every target was reached by both codes within its runs; nothing is "not reached".

## Node calibration: block2 at the same settings on the two nodes
| run | a test run (<node>) | a test run (<node>) | energy |
|---|---|---|---|
| S = 0, M = 700, 64 threads: whole run | 266.6 s | 278.2 s (+4 %) | identical (−26.6445041239) |
| S = 0, M = 700: to 1e-3 / 3e-4 / 1e-4 | 74 / 134 / 134 s | 82 / 141 / 141 s (+5 to +10 %) | |
| S = 1, M = 300, 64 threads: whole run | 281.2 s | 297.9 s (+6 %) | identical (−26.5048466508) |

## Our CPU engine: cores (same node, taskset; library OpenMP threads = cores, BLAS on one thread)
| cores | D = 600 singlet, whole run | D = 600 triplet | one sweep at D = 1200 (singlet, the first at that D) |
|---|---|---|---|
| 8 | 128.9 s | 157.1 s | 40.0 s |
| 32 | 122.9 s | 146.2 s | 36.4 s |
| 64 | 129.5 s | 156.2 s | 39.3 s |
Other ways of using the cores, D = 600 singlet: one library thread with 8 BLAS threads 358.6 s; one library
thread with 64 BLAS threads stopped after 1337 s; 8 library threads x 8 BLAS threads on 64 cores 198.4 s.
block2: M = 700 with 8 threads 308 / 3080 s against 64 threads 267 / 2671 s (S = 0 / 1; a test run).

## Our CPU runs
| run | energy | error | whole run | peak RSS |
|---|---|---|---|---|
| D = 600, S_z = 0, 32 cores | −26.64391043 | 6.5e-4 | 122.9 s | 1.2 GiB |
| D = 600, S_z = 1, 32 cores | −26.50725001 | 1.6e-3 | 146.2 s | 1.1 GiB |
| D = 1200, S_z = 0, 32 cores | −26.64444724 | 1.1e-4 | 487.7 s | 3.9 GiB |
| D = 1200, S_z = 1, 32 cores | −26.50851856 | 3.4e-4 | 526.8 s | 3.9 GiB |
| D = 2400, S_z = 0, 8 cores (shared node) | −26.64454778 | 1.2e-5 | 1800.5 s | 10.6 GiB |
| D = 2400, S_z = 1, 8 cores (shared node) | −26.50886114 | 1.1e-6 | 2231.0 s | 10.7 GiB |
