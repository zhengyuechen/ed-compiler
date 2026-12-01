Copy of research/(internal) (copied 2026-11-30; the original is not maintained here)

# Time to the gap of the 60-spin YC6 on one H100 (job numbers in the notes below)

References: singlet -26.64456, triplet -26.50886226 (not independent). T = start-up + singlet time to its target + triplet time to its target; "–" = not reached in the run. Per sweep = mean time of the sweeps at the final D.

| code | setting | D | per sweep at D | singlet: sweep (s) at 1e-3 / 3e-4 / 1e-4 | triplet: sweep (s) at 1e-3 / 3e-4 / 1e-4 | T(1e-3) | T(3e-4) | T(1e-4) | final errors S / T |
|---|---|---|---|---|---|---|---|---|---|
| v3 (ours), K = 0 given | standard schedule, seed 0 | 1200 | 3.2 s | 5 (23) / 6 (27) / – | 6 (27) / – / – | 50 s | – | – | 1.1e-04 / 3.4e-04 |
| v3 (ours), K = 0 given | standard schedule, seed 1 | 1200 | 3.0 s | 5 (23) / 6 (27) / – | 6 (25) / – / – | 49 s | – | – | 1.1e-04 / 3.5e-04 |
| v3 (ours), K = 0 given | standard schedule, seed 2 | 1200 | 3.3 s | 6 (27) / 6 (27) / – | 6 (27) / – / – | 55 s | – | – | 1.1e-04 / 3.3e-04 |
| v3 (ours), K = 0 given | standard schedule, seed 0 | 2400 | 5.5 s | 5 (30) / 5 (30) / 6 (35) | 5 (31) / 6 (38) / 7 (43) | 61 s | 68 s | 77 s | 1.2e-05 / 2.7e-06 |
| v3 (ours), K = 0 given | standard schedule, seed 1 | 2400 | 5.1 s | 4 (23) / 5 (29) / 5 (29) | 5 (30) / 5 (30) / 6 (35) | 53 s | 58 s | 64 s | 1.3e-05 / 2.9e-06 |
| v3 (ours), K = 0 given | standard schedule, seed 2 | 2400 | 5.6 s | 5 (30) / 5 (30) / 6 (36) | 5 (31) / 6 (39) / 7 (43) | 62 s | 69 s | 79 s | 1.2e-05 / 6.1e-10 |
| ITensorMPS.jl 0.4.2 + CUDA, dense | T2 schedule; triplet from a random MPS | 1200 | 16.6 s | 5 (76) / – / – | – / – / – | – | – | – | 4.1e-04 / 1.2e-03 |
| ITensorMPS.jl 0.4.2 + CUDA, dense | T2 schedule; triplet from a random MPS | 2400 | 82.0 s | 5 (89) / 5 (89) / 6 (163) | 9 (377) / 12 (635) / – | 493 s (444) | 751 s (702) | – | 5.7e-05 / 2.5e-04 |
| ITensorMPS.jl 0.4.2 + CUDA, dense | T2 schedule; triplet from a product state with S_z = 1 (singlet of the run above) | 2400 | 82.8 s | 5 (89) / 5 (89) / 6 (163) | 8 (356) / 10 (529) / – | 472 s (423) | 645 s (596) | – | 5.7e-05 / 1.6e-04 |
| YASTN 2.0, torch + CUDA, U(1) | no_fusion, SVD on the host, Lanczos size 3 | 1200 | 22.8 s | 10 (172) / – / – | – / – / – | – | – | – | 5.1e-04 / 1.7e-03 |
| YASTN 2.0, torch + CUDA, U(1) | no_fusion, SVD on the host, Lanczos size 5 | 1200 | 25.9 s | 7 (121) / – / – | – / – / – | – | – | – | 4.1e-04 / 1.1e-03 |
| YASTN 2.0, torch + CUDA, U(1) | no_fusion, SVD on the host, Lanczos size 3 | 2400 | 70.5 s | 10 (401) / 16 (827) / – | – / – / – | – | – | – | 2.5e-04 / 1.0e-03 |

T in brackets: without the ~49 s of Julia compilation. Notes per code:
- v3 (ours), K = 0 given: start-up = Python imports, not timed (a few seconds); kernels from warm caches.
- ITensorMPS.jl 0.4.2 + CUDA, dense: start-up = process clock at the first sweep (MPO, load of CUDA); sweep 1 of the first state holds ~49 s of compilation.
- YASTN 2.0, torch + CUDA, U(1): start-up = imports + MPO + initial state.
- v3 runs: results/2026-11-23_dmrg-gpu-r3 (r3_gpu3_*), K = 0 given in advance; finding the momentum costs 2.9x with all three momenta, ~2x using the K = 1/2 degeneracy (v3_momenta/, a test run). ITensor: a test run. YASTN: a test run (setting from pilot 4680780). ITensor and YASTN do not use the momentum around the cylinder; ITensor uses no symmetry at all.
