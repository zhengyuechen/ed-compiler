# Working on ed-compiler

Start with [README.md](README.md) for the CLI entry point, [docs/GUIDE.md](docs/GUIDE.md) for the functional module map, [docs/VERSIONS.md](docs/VERSIONS.md) for DMRG version history, and [CHANGELOG.md](CHANGELOG.md) for recent behavior changes. Trace one real call from CLI/benchmark through solver selection to the kernel, reading the matching test and host numerical reference alongside the production GPU engine.

## Repository layout by function

- `src/edc/`: the installable package `edc` (`pip install -e .`; the package list in `pyproject.toml` is checked by `tests/check_package.py`). Module map in [docs/GUIDE.md](docs/GUIDE.md):
  - `edc` (`src/edc/__init__.py`): the operator compiler, the S_z engine on the CPU, compile cache; `edc.cli`, `edc.tridiag`, `edc.link` (two-rank GPU transport), `edc.nlce`, `edc/vendor/` (OpenMP runtime for macOS).
  - `edc.lattice`: `clusters` (square, triangular, honeycomb, kagome tori), `square` (square-lattice clusters and J1-J2 models).
  - `edc.ed`: exact diagonalisation: `k`, `sub`, `glayout` (+ `glayout_native`, `layout3`, `layout_shards`), `rows`, `gpu`, `gpu_lean`, `mgpu`; planning and selection (`plan`, `autolayout`, `execution`, `execution_cache`, `batch_plan`); `levels`, `scan`, `family`, `measure`, `dsf`, `parton`, `triplet_source`.
  - `edc.hubbard`: `kron` (no spatial symmetry), `gpu`, `sym` (lattice symmetries; also `sym.sectors()`, the block list used by the FTLM driver).
  - `edc.dmrg`: `layer` (CPU layer DMRG, models and cylinders), `gpu` (the GPU engine), `state`, `vector`, `excited`, `mirror`, `combine`, `contract`, `twist`, `sparse_layers`, `su2_sym`, `rsp` (real-space parallel, experimental), `gpu_stub`.
  - `edc.umps`: infinite cylinders: `vumps`, `excitations`, `excitations_dist`, `probe`, `block`, `batch`, `group`, `slab`.
- `bench/`: benchmark and verification scripts organized by function (see [bench/README.md](bench/README.md)):
  - `bench/regression.py`: repository test runner.
  - `bench/ed/`: ED benchmarks, XDiag scripts, layout/execution selection checks, multi-GPU and link transport probes.
  - `bench/dmrg/`: DMRG contract/vector benchmarks, GPU DMRG benchmarks (`bench/dmrg/gpu/`), level comparisons (`bench/dmrg/levels/`), opponent baselines (`bench/dmrg/opponents/`).
  - `bench/ftlm/`: full-sector FTLM thermodynamics (`thermo_run.py`, `thermo_post.py`, `thermo_xxz_report.py`), XXZ checks, `sqw_xxz.py`.
  - `bench/spectra/`: low-energy levels, spin/chirality probes, spin correlations, Ising effective models, dispersion curves.
  - `bench/compare/`: cross-package comparisons (`bench/compare/summer/`).
  - `bench/data/`: recorded reference JSONL files.
- `explore/`: research drivers (`explore/su2ed/`, `explore/dmrg/`, `explore/kagome_gap/`, `explore/kagome_inf/`).
- `gapcert/`, `tests/`, `docs/`, `examples/`, `benchmarks/`.

## Canonical production engines (do not target legacy layers)

- **U(1) + space-group ED**:
  - Use `src/edc/ed/glayout.py` (`LayoutEngine`, `pair_unroll=True`, `real_form=True`) for large symmetry blocks that benefit from sublattice layouts.
  - Use `src/edc/ed/sub.py` (`SubEngine`, stored connectivity) for medium blocks whose connectivity fits in memory (faster than `LayoutEngine` once the compile cache is warm).
  - Use `src/edc/ed/mgpu.py` (`MultiGPU`, bulk transposes) for single-sector $S_z$ runs spanning multiple GPUs.
- **SU(2) x momentum ED & custom BLAS/GEMM backends**:
  - Drivers: `explore/su2ed/su2ed_distsym.py` (GPU / multi-GPU) and `explore/su2ed/su2ed_cpu.py` (CPU).
  - **Custom GPU SM90 FP64 GEMM**: `explore/su2ed/su2ed_kernels.py` implements `mma.sync.m16n8k16` kernels with K-merged stage 2 and cached per-shape empirical tile auto-tuning on H100/H200 (`sm_90`), replacing grouped cuBLAS for 1.74–2.15x end-to-end speedups (`6.8 -> 12.6 TF/s`; [benchmarks/results/2026-12-05_su2ed-tflops/README.md](benchmarks/results/2026-12-05_su2ed-tflops/README.md)).
  - **Custom CPU SIMD GEMM**: `explore/su2ed/su2ed_cpu.py` generates plan-specialised C/OpenMP AVX-512/AVX2/NEON GEMM kernels with packed reduced matrices, replacing OpenBLAS on small/repeated shapes for a 9.4x product speedup at 36d ([benchmarks/results/2026-12-02_su2ed-cpu-backend/README.md](benchmarks/results/2026-12-02_su2ed-cpu-backend/README.md)).
- **GPU DMRG (finite cylinders & tori)**:
  - **Current production default**: `src/edc/dmrg/gpu.py` (`DMRGGPU3g1slab`, `dmrg-shared-slab` — grouped cuBLAS calls + shared `S^L`/`S^R` slab, with optional `trlan=(12, 4)` FP32 Krylov basis).
  - The classes of `edc/dmrg/gpu.py` before `DMRGGPU3g1slab` are the layers it is built from (`DMRGGPU3g` is also the base of the torus engine `explore/kagome_gap/torus/gpu_far.py`). Earlier versions and their measurements are listed in [docs/VERSIONS.md](docs/VERSIONS.md); their code is in the git history.
- **FTLM & thermodynamics**: `bench/ftlm/thermo_run.py` + `bench/ftlm/thermo_post.py` + `src/edc/nlce.py`.
- **Infinite cylinders**: `src/edc/umps/vumps.py`, `src/edc/umps/excitations.py`, `src/edc/umps/excitations_dist.py`.

## Performance & native C/C++/CUDA rule (mandatory for new features)

- **Do not write numerical hot loops in pure Python.** Any new feature or extension involving basis/cluster enumeration, Hamiltonian or operator assembly, matrix-vector products, Lanczos/FTLM/DMRG inner loops, stabilizer/group-action loops, or large parameter/cluster sweeps MUST execute in compiled **C/C++ (OpenMP + SIMD/LAPACK)** or **CUDA** (either compiled native libraries/binaries or code-generated C/CUDA kernels), never in pure Python/NumPy loops.
- **Keep Python strictly as a thin orchestration and light post-processing layer** (CLI/config parsing, job sharding, plotting, reading experimental tables, writing JSON/Markdown reports). Avoid per-step `Device().synchronize()` calls inside Lanczos loops, per-column Python dense-assembly loops, or Python loops over basis states, clusters, or symmetry elements.
- **Reuse existing compiled GEMM/BLAS and layout kernels** (`explore/su2ed/su2ed_kernels.py`, `explore/su2ed/su2ed_cpu.py`, `src/edc/ed/glayout.py`, `src/edc/dmrg/gpu.py`) instead of falling back to slow generic Python or unbatched vendor BLAS calls.

## Make and check the change

- Check branch and working files before editing; keep unrelated changes and staged files intact (compare with `git show HEAD:path` if index and working tree disagree).
- Extend the existing call path and reuse its layout, symmetry labels, and solver interfaces. Exercise the actual entry point on a small known case (energies, sectors, residuals); for speed or memory claims, compare identical state, parameters, and hardware, recording command and code revision.
- Add an entry to [CHANGELOG.md](CHANGELOG.md) for behavior, solver selection, default, reproducibility, or workflow changes, pointing to the test or commit and distinguishing completed vs queued checks.
