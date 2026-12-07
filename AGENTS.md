# Working on ed-compiler

Start with [README.md](README.md) for the CLI entry point, [docs/GUIDE.md](docs/GUIDE.md) for the functional module map, [docs/VERSIONS.md](docs/VERSIONS.md) for DMRG version history, and [CHANGELOG.md](CHANGELOG.md) for recent behavior changes. Trace one real call from CLI/benchmark through solver selection to the kernel, reading the matching test and host numerical reference alongside the production GPU engine.

## Repository layout by function

- `src/`: installable library modules (`edc*.py`, flat layout enforced by `pyproject.toml` and `tests/check_package.py`). Grouped by role in [docs/GUIDE.md](docs/GUIDE.md):
  - **ED (U(1) + lattice symmetries / multi-GPU)**: `edc.py`, `edc_k.py`, `edc_gpu.py`, `edc_gpu_lean.py`, `edc_lattice.py`, `edc_lattices.py`, `edc_sub.py`, `edc_layout3.py`, `edc_glayout.py`, `edc_mgpu.py`, `edc_hubbard*.py`, `edc_rows.py`, `edc_plan.py`, `edc_cli.py`, `edc_autolayout.py`, `edc_execution*.py`, `edc_glayout_native.py`, `edc_batch_plan.py`, `edc_layout_shards.py`.
  - **FTLM, NLCE & Spectra**: `edc_nlce.py`, `edc_levels.py`, `edc_tridiag.py`, `edc_scan.py`, `edc_family.py`, `edc_measure.py`, `edc_dsf.py`, `edc_parton.py`.
  - **Cylinder/Torus DMRG (CPU & GPU)**: `edc_dmrg.py`, `edc_dmrg_contract.py`, `edc_dmrg_sharedslab.py`, `edc_dmrg_gpu3g1slab_lut.py`, base/legacy layers (`edc_dmrg_*.py`), state/excited utilities (`edc_dmrg_state.py`, `edc_dmrg_excited.py`, `edc_dmrg_mirror.py`, `edc_dmrg_combine.py`, `edc_dmrg_vector.py`), `edc_twist.py`, `edc_sparse_layers.py`.
  - **Infinite Cylinders (VUMPS & Excitations)**: `edc_umps_gpu.py`, `edc_uexc_gpu.py`, `edc_uprobe.py`, `edc_ublock.py`, `edc_ugroup.py`, `edc_ubatch.py`, `edc_uslab.py`, `edc_uexc_dist.py`, `edc_link.py`.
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
  - Use `src/edc_glayout.py` (`LayoutEngine`, `pair_unroll=True`, `real_form=True`) for large symmetry blocks that benefit from sublattice layouts.
  - Use `src/edc_sub.py` (`SubEngine`, stored connectivity) for medium blocks whose connectivity fits in memory (faster than `LayoutEngine` once the compile cache is warm).
  - Use `src/edc_mgpu.py` (`MultiGPU`, bulk transposes) for single-sector $S_z$ runs spanning multiple GPUs.
- **SU(2) x momentum ED & custom BLAS/GEMM backends**:
  - Drivers: `explore/su2ed/su2ed_distsym.py` (GPU / multi-GPU) and `explore/su2ed/su2ed_cpu.py` (CPU).
  - **Custom GPU SM90 FP64 GEMM**: `explore/su2ed/su2ed_kernels.py` implements `mma.sync.m16n8k16` kernels with K-merged stage 2 and cached per-shape empirical tile auto-tuning on H100/H200 (`sm_90`), replacing grouped cuBLAS for 1.74–2.15x end-to-end speedups (`6.8 -> 12.6 TF/s`; [benchmarks/results/2026-12-05_su2ed-tflops/README.md](benchmarks/results/2026-12-05_su2ed-tflops/README.md)).
  - **Custom CPU SIMD GEMM**: `explore/su2ed/su2ed_cpu.py` generates plan-specialised C/OpenMP AVX-512/AVX2/NEON GEMM kernels with packed reduced matrices, replacing OpenBLAS on small/repeated shapes for a 9.4x product speedup at 36d ([benchmarks/results/2026-12-02_su2ed-cpu-backend/README.md](benchmarks/results/2026-12-02_su2ed-cpu-backend/README.md)).
- **GPU DMRG (finite cylinders & tori)**:
  - **Current production default**: `src/edc_dmrg_sharedslab.py` (`DMRGGPU3g1slab`, `dmrg-shared-slab` — grouped cuBLAS calls + shared `S^L`/`S^R` slab, with optional `trlan=(12, 4)` FP32 Krylov basis).
  - **LUT / device-table variant**: `src/edc_dmrg_gpu3g1slab_lut.py` (`DMRGGPU3g1slabLUTDev`).
  - **Base chain & legacy aliases**: `edc_dmrg_gpu.py`, `edc_dmrg_devenv.py`, `edc_dmrg_devmove.py`, `edc_dmrg_grouped.py`, and `edc_dmrg_groupedlog.py` are evolutionary base classes in the inheritance chain; `edc_dmrg_gpu{2,3,3g,3g1slab,3gr,3r,3s}.py` are one-line backward-compatibility aliases (see [docs/VERSIONS.md](docs/VERSIONS.md)). Extend the current top engine (`edc_dmrg_sharedslab.py`), not legacy layers or aliases.
- **FTLM & thermodynamics**: `bench/ftlm/thermo_run.py` + `bench/ftlm/thermo_post.py` + `src/edc_nlce.py`.
- **Infinite cylinders**: `src/edc_umps_gpu.py`, `src/edc_uexc_gpu.py`, `src/edc_uexc_dist.py`.

## Performance & native C/C++/CUDA rule (mandatory for new features)

- **Do not write numerical hot loops in pure Python.** Any new feature or extension involving basis/cluster enumeration, Hamiltonian or operator assembly, matrix-vector products, Lanczos/FTLM/DMRG inner loops, stabilizer/group-action loops, or large parameter/cluster sweeps MUST execute in compiled **C/C++ (OpenMP + SIMD/LAPACK)** or **CUDA** (either compiled native libraries/binaries or code-generated C/CUDA kernels), never in pure Python/NumPy loops.
- **Keep Python strictly as a thin orchestration and light post-processing layer** (CLI/config parsing, job sharding, plotting, reading experimental tables, writing JSON/Markdown reports). Avoid per-step `Device().synchronize()` calls inside Lanczos loops, per-column Python dense-assembly loops, or Python loops over basis states, clusters, or symmetry elements.
- **Reuse existing compiled GEMM/BLAS and layout kernels** (`explore/su2ed/su2ed_kernels.py`, `explore/su2ed/su2ed_cpu.py`, `src/edc_glayout.py`, `src/edc_dmrg_sharedslab.py`) instead of falling back to slow generic Python or unbatched vendor BLAS calls.

## Make and check the change

- Check branch and working files before editing; keep unrelated changes and staged files intact (compare with `git show HEAD:path` if index and working tree disagree).
- Extend the existing call path and reuse its layout, symmetry labels, and solver interfaces. Exercise the actual entry point on a small known case (energies, sectors, residuals); for speed or memory claims, compare identical state, parameters, and hardware, recording command and code revision.
- Add an entry to [CHANGELOG.md](CHANGELOG.md) for behavior, solver selection, default, reproducibility, or workflow changes, pointing to the test or commit and distinguishing completed vs queued checks.
