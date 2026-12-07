# DMRG layer solves by thick-restart Lanczos with an FP32 basis (2026-12-06)

Question: can the Krylov basis of the layer solves of the GPU cylinder DMRG (`DMRGGPU3g1slab`) be held in FP32 and
restarted, to cut the device-memory peak, without losing energy accuracy or time?

Method (engine option `DMRGGPU3g1slab(..., trlan=(12, 4))`, off by default): thick-restart Lanczos with at most 12
basis vectors; at a restart the 4 lowest Ritz vectors are kept with the arrow-shaped projected matrix.  The basis is
stored in FP32; products, dot products (two-pass classical Gram-Schmidt against the stored basis), the projected
matrix and the Ritz vector are FP64.  Stop rule, product cap (40 products, as the default Lanczos) and solve record
are those of the default solve.  The default keeps up to 40 FP64 Lanczos vectors.

Schedule for every run (`explore/dmrg/bench_trlan_converged.py`, `explore/dmrg/trlan_seed_check.py`): sweeps at D/4
and D/2 with noise 1e-4, an expansion ladder at D (alpha 1e-2 ... 1e-5, tolerance 3e-5), then closing sweeps at
alpha = 0, tolerance 1e-6, until two consecutive sweeps agree to 1e-7.  Kagome Heisenberg cylinders, S_z = 0, K = 0,
one H100 per run.

## Results

| Cylinder, D | Solver | Closing sweeps | Energy | vs default | Products | Time | Pool peak |
|---|---|---|---|---|---|---|---|
| YC6, 24 spins, D=400 | default | 2 | -10.8674494872 | | 483 | 3.0 s | 0.26 GiB |
| | TRLan FP32 | 2 | -10.8674494900 | -2.8e-9 | 488 | 3.1 s | 0.12 GiB |
| YC6, 60 spins, D=2400 | default | 6 | -26.6445354584 | | 4664 | 352 s | 9.83 GiB |
| | TRLan FP32 | 5 | -26.6445385216 | -3.1e-6 | 4715 | 332 s | 5.76 GiB |
| | TRLan FP32, cap 80 | 5 | -26.6445372646 | -1.8e-6 | 5979 | 364 s | 5.38 GiB |
| YC8, 56 spins, D=2400 | default | 13 | -24.9347329548 | | 5291 | 549 s | 27.22 GiB |
| | TRLan FP32 | 12 | -24.9347459555 | -1.30e-5 | 5604 | 571 s | 15.23 GiB |
| | TRLan FP32, cap 80 | 11 | -24.9347419375 | -9.0e-6 | 4990 | 502 s | 15.15 GiB |

Device pool peak 41-45 % lower at D = 2400.  With the cap of 40: products +1 % and +6 %, time -6 % and +4 %.

## Where the energy differences come from

The closing sweeps lower the energy geometrically (factor about 0.8 per sweep on YC8), so each run stops at its own
level; the levels depend on the path taken during the noise and expansion sweeps.

YC8, 56 spins, D = 2400, the same schedule, every row to the same stop (12 or 13 closing sweeps):

| Solver | Seed | Energy | Pool peak | Ritz value minus Rayleigh quotient |
|---|---|---|---|---|
| default | 0 | -24.9347329548 | 27.22 GiB | |
| default | 1 | -24.9347398980 | 27.6 GiB | -7e-15 |
| TRLan, FP32 basis | 0 | -24.9347459555 | 14.4 GiB | -4e-15 |
| TRLan, FP32 basis | 1 | -24.9347483817 | 14.1 GiB | 4e-15 |
| TRLan, FP64 basis | 0 | -24.9347508716 | 17.8 GiB | -4e-15 |

- The default alone moves by 6.9e-6 between seeds.  Every TRLan run ended below both default runs; why the restarted
  solve ends lower is not established.
- FP32 against FP64 basis, same seed and code: 4.9e-6 apart (FP64 lower), the size of the seed spread.  One pair does
  not tell whether the FP32 basis costs anything at this level; it does not cost more than the seed spread.
- Most of the memory saving comes from the restart (12 instead of 40 vectors); the FP32 basis takes off another
  3.4 GiB on YC8.
- The reported energy is a true energy: the Ritz value of the last solve equals the FP64 Rayleigh quotient <x|H|x> of
  the stored vector to 1e-14 in every row (one extra product at the end; `tests/test_dmrg_trlan.py` checks it to
  1e-10).
- The engine option and the solver copy in `bench_trlan_converged.py` give the same seed-0 run to all printed digits
  (-24.9347459555, 5604 products).
- Times of these five runs ranged from 590 to 905 s on different nodes and are not compared here; the main table's
  times are from one job per cylinder.

Use: the option cuts the device-memory peak of a run by 41-45 % at D = 2400 at no cost in energy; it does not make
a run faster.  The default is unchanged.

## Reproduce

From the repository root:

```sh
python explore/dmrg/bench_trlan_converged.py --suite yc6          # YC6-24 and YC6-60 table rows
python explore/dmrg/bench_trlan_converged.py --suite yc8          # YC8-56 rows
python explore/dmrg/trlan_seed_check.py out.json 5 4 2400 1 base      # seed rows; modes base | trlan32 | trlan64
python -m unittest tests/test_dmrg_trlan.py
```

`seed_runs.json` holds the records of the four `trlan_seed_check.py` runs (energy after every sweep).
`bench_trlan_converged.py` carries its own copy of the solver (the version that was then moved into the engine; the
only difference is the solve of tensors of at most 64 numbers); `trlan_seed_check.py` uses the engine option.
