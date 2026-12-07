# DMRG on one GPU: the benchmark problems

Run with `bench60.py D gpu` (the engine `edc.dmrg.gpu.DMRGGPU3g1slab`) or `bench60.py D host`. The version tables below
are the measurements of the earlier versions under their names of the time; that code is no longer in the package
(see `docs/VERSIONS.md`).

Model: nearest-neighbour Heisenberg antiferromagnet, H = sum over bonds S_i . S_j (J = 1), on kagome YC6 cylinders
(open along the axis, three unit cells = six chain sites around). The bond lists are plain text (`bonds_18.txt`,
`bonds_60.txt`: first line N, then `i j J` with sites from 0, numbered layer by layer), so any code can run them.

| problem | lattice | what is asked | reference |
|---|---|---|---|
| A (correctness) | 2 rings and a last layer, 18 spins | lowest S = 0 level, lowest S = 1 level, their difference | exact diagonalisation: −7.7008599026, −7.4423397445, 0.2585201582 |
| B (performance) | 7 rings, 60 spins | lowest level of S_z = 0; time to reach a total-energy error of 1e-3, 3e-4, 1e-4 | −26.64456 (block2, SU(2): −26.64454847 at 1200 multiplets, last digits extrapolated) |

What a run reports (`bench60.py`, one JSON per run): energy and seconds of every sweep, the time of a full sweep at
the final bond dimension (with and without subspace expansion), the total time, the time at which each energy target
was first reached, where the time went, the peak device memory (from `nvidia-smi`, sampled by `job.sh`, so the same
measure applies to every code), and which symmetries and precision the code used.

Files: `check_small.py` (problem A on the GPU, and device against host products), `bench60.py` (problem B),
`emulate_kernels.py` (the index arithmetic of the CUDA kernels in Python against the host product; no GPU needed),
`itensor_kagome.jl` (external baseline: ITensorMPS.jl with CUDA), `job.sh` (wrapper with the memory sampler).
Every run of a back-end version keeps its JSON in `results/<date>_dmrg-gpu/` with the version tag in the name.

## Versions and first results (one H100, 4 CPU cores, 2026-11-23)

| name in `bench60.py` | what it is |
|---|---|
| `hybrid` | the earlier GPU implementation (outside package `hybrid_dmrg.py`, `heff_replay.py`), unchanged; needs its folder on `PYTHONPATH` |
| `gpu` | version 0: layer solves on the device, moves and environments on the host |
| `gpu1a` | first attempt at the moves: every block factored on the device (slower; kept as a record) |
| `gpu1` | version 1: blocks with at least 48 columns and four times as many rows factored on the device; run with `OPENBLAS_NUM_THREADS=1` |

Problem B, total seconds (time to an error of 1e-3 / 3e-4 / 1e-4): D = 600: hybrid 96 (59 / – / –), v0 61 (35 / – / –),
v1 36 (24 / – / –); D = 1200: hybrid 173 (74 / 94 / –), v0 118 (46 / 60 / –), v1 83 (34 / 44 / –); D = 2400: v0 308
(95 / 95 / 132), v1 283 (78 / 78 / 112). Next bottleneck by measurement: the growth of the environments on the host.
`profile_host.py` and `micro_svd.py` are the two measurements that decided the change.

## Round 2 (2026-11-23 afternoon)

| name in `bench60.py` | what it is |
|---|---|
| `gpu1` | version 1, tag dmrg-gpu-v1 (fixed baseline); run with `OPENBLAS_NUM_THREADS=1` |
| `gpu1t` | version 1 with BLAS threads 1 in the moves and 4 while environments grow on the host (`edc_dmrg_gpu2.DMRGGPU1t`) |
| `gpu2` | version 2: environments grown on the device and kept there (`edc_dmrg_gpu2.DMRGGPU2`); `OPENBLAS_NUM_THREADS=1` |

Problem B, S_z = 0, total seconds (time to 1e-3 / 3e-4 / 1e-4): D = 1200: v1 84 (35 / 45 / –), v1t 69 (31 / 39 / –),
v2 48 (26 / 32 / –); D = 2400: v1 285 (79 / 79 / 113), v1t 196 (62 / 62 / 85), v2 109 (43 / 43 / 56). Device memory in
use at once at D = 2400: 10.4 GiB (v1), 10.8 GiB (v2); nvidia-smi shows 74–77 GiB because the cupy pool keeps freed
blocks. `check_env.py` compares the device environments with the host library; `compare.py` makes the table;
`MEMHOOK=1 bench60.py ...` measures the in-use peak (such runs are not timed).
