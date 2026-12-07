# Guide

The [README](../README.md) has the quick start. This page lists the modules and shows the less common entry points.
Run the commands from the repository root after `python -m pip install -e .` (or with `PYTHONPATH=src`).

## Modules

### Exact Diagonalization (Core, Lattices, Layout, Multi-GPU)

| Module (in `src/`) | What |
|---|---|
| `edc.py` | spin-1/2 models (exchange, zz, field, any bonds), Sz sectors, site-permutation groups at momentum zero; matrix-free, row-blocked and stored kernels; autotune; C/OpenMP |
| `edc_k.py` | translation symmetry at any momentum (complex), C/OpenMP |
| `edc_gpu.py` | CUDA versions: table engine (setup on the GPU), any momentum, memory-lean engines (bitmap rank, representatives on the fly), rectangle space groups |
| `edc_gpu_lean.py` | memory-lean GPU engine for any cluster and sector (momentum, 1D irrep, spin flip), table-based representative search, two-vector Lanczos, compiled observables |
| `edc_lattice.py` | square-lattice clusters with any periodic vectors (tilted included), point groups, momenta, 1D irreps, J1-J2 models |
| `edc_lattices.py` | triangular, honeycomb, kagome (and square) clusters; point groups C4v/C6v; all 1D irreps of any little group |
| `edc_sub.py` | spin engine with sublattice-table representatives and a compact index; C/OpenMP and CUDA; several GPUs of one node; other symmetric operators on the same tables (`operator`) |
| `edc_layout3.py` | kagome, nearest-neighbour Heisenberg, sector k = 0 / trivial irrep / spin-flip even on clusters with inversion only: one product through three layouts of the vector; `solve engine=layout3`; 2.3 times the on-the-fly sub engine on one H100 at 36 sites |
| `edc_glayout.py` | spin-1/2 models on kagome, triangular and square clusters, any symmetry block (momentum, 1D irrep, spin flip, any S_z; XXZ, further-neighbour bonds): the product through layouts of the vector (`solve engine=layout`; C/OpenMP and CUDA; same interface as `edc_sub.SubEngine`, `pair_unroll=True`, `real_form=True`) |
| `edc_mgpu.py` | bulk-transpose multi-GPU S_z product across several GPUs of one node |
| `edc_hubbard.py`, `edc_hubbard_gpu.py` | Fermi-Hubbard with fixed N↑, N↓, species-product kernel |
| `edc_hubbard_sym.py` | Fermi-Hubbard with translations, point group (1D irreps), any momentum and spin flip; representatives found species by species; one generated source for C/OpenMP and CUDA |
| `edc_rows.py` | ring-of-rows engine: total spin S = 0 together with both translations on tori |
| `edc_plan.py` | measure, then choose: the fastest product for this machine and sector |
| `edc_cli.py` (command `edc`) | plain-text model description (`lattice`, `model`, `couplings`, `bond`, `sector [all]`, `solve`, `measure`) for all lattices and engines |
| `edc_autolayout.py` | optional CPU partition discovery and selection; exact symbolic dimensions/layout counts, construction-memory screening, heuristic or measured selection, explicit tuning cost |
| `edc_execution.py`, `edc_execution_cache.py` | opt-in joint layout and scalar-kernel selection for ordinary ED; explicit setup/pilot costs, memory admission, and validated cross-process JSON choice reuse |
| `edc_glayout_native.py`, `edc_batch_plan.py` | opt-in native scalar/batch orchestration and measured native-versus-fused batch selection; explicit pilot/workspace budgets, live-retune-safe products |
| `edc_layout_shards.py` | experimental single-process reference for spectator-column sharding; exact gather/reduce payload counts for a defined protocol, with work-balance tradeoffs |

### Thermodynamics, FTLM, NLCE & Spectra

| Module (in `src/`) | What |
|---|---|
| `edc_nlce.py` | site-based numerical linked-cluster expansion (NLCE) for spin-1/2 XXZ models on the triangular lattice in a field along z, with Wynn resummation |
| `edc_levels.py`, `edc_tridiag.py` | the lowest distinct levels of one block by two-vector Lanczos, stopped by an error bound on every Ritz value; tridiagonal eigensolver helpers |
| `edc_scan.py`, `edc_family.py` | H_A + λ H_B parameter scans as one family (reduced basis on one stored connectivity) |
| `edc_measure.py` | spin structure factor S(Q), M²(Q) of a sector's ground state on any lattice (Cartesian positions, star of Q) |
| `edc_dsf.py` | longitudinal and spin-flip dynamical structure factor between translation sectors |
| `edc_parton.py` | Gutzwiller-projected parton states in the translation-sector bases |

### Finite-Cylinder & Torus DMRG (CPU & GPU)

| Module (in `src/`) | What |
|---|---|
| `edc_dmrg.py` | CPU cylinder DMRG; optional `vector_ops=streamed` avoids large temporary products in FP64 Krylov updates |
| `edc_dmrg_contract.py` | optional immutable DMRG plan cache and sparse slab schedules; `contraction=baseline`, `cached`, or `planned` |
| `edc_dmrg_sharedslab.py` | **current production GPU DMRG default** (`dmrg-shared-slab`, `DMRGGPU3g1slab`): grouped cuBLAS products sharing one `S^L`/`S^R` slab, optional `trlan=(12, 4)` FP32 Krylov basis |
| `edc_dmrg_gpu3g1slab_lut.py` | LUT / device-table variant (`DMRGGPU3g1slabLUTDev`) of the shared-slab GPU DMRG engine |
| `edc_dmrg_gpu.py`, `edc_dmrg_devenv.py`, `edc_dmrg_devmove.py`, `edc_dmrg_factor.py`, `edc_dmrg_factorpick.py`, `edc_dmrg_solvelog.py`, `edc_dmrg_grouped.py`, `edc_dmrg_groupedlog.py` | evolutionary base chain inherited by `edc_dmrg_sharedslab.py`; [VERSIONS.md](VERSIONS.md) maps all version names and legacy aliases (`edc_dmrg_gpu*.py`) |
| `edc_dmrg_state.py`, `edc_dmrg_excited.py`, `edc_dmrg_mirror.py`, `edc_dmrg_combine.py`, `edc_dmrg_vector.py` | saved DMRG states; further states of one sector; mirror images; combinations and Ritz energies in a span; states as vectors for checks |
| `edc_dmrg_rsp.py`, `edc_dmrg_gpu_stub.py` | experimental real-space parallel DMRG; host stub for non-GPU testing |
| `edc_twist.py`, `edc_sparse_layers.py` | twisted boundary conditions; layer bases of more than 12 spins |

### Infinite Cylinders (VUMPS & Excitations)

| Module (in `src/`) | What |
|---|---|
| `edc_umps_gpu.py`, `edc_uexc_gpu.py`, `edc_uprobe.py` | uniform MPS (VUMPS) of infinite cylinders, plane-wave excitations at any momentum, probe-started spectra, on the GPU |
| `edc_ublock.py`, `edc_ugroup.py`, `edc_ubatch.py`, `edc_uslab.py` | merged layers, grouped and batched transfer steps, slab stacks in label chunks for the infinite-cylinder code |
| `edc_uexc_dist.py`, `edc_link.py` | the excitation product split over two GPUs or two nodes; two-rank GPU transport |

### SU(2) Helpers & Custom GEMM/BLAS Backends

| Module / Research Driver | What |
|---|---|
| `edc_su2_sym.py`, `edc_triplet_source.py` | symmetries of saved SU(2) layer states; position-defined spin rules measured against the lowest triplet |
| [`explore/su2ed/su2ed_kernels.py`](../explore/su2ed/su2ed_kernels.py) | custom H100 SM90 FP64 `mma.sync.m16n8k16` K-merged GEMM kernels + cached per-shape tile auto-tuner (replaces grouped cuBLAS on compute capability 9.0) |
| [`explore/su2ed/su2ed_cpu.py`](../explore/su2ed/su2ed_cpu.py) | custom CPU C/OpenMP AVX-512/AVX2/NEON plan-specialised GEMM kernels with packed reduced matrices |
| [`explore/dmrg/`](../explore/dmrg) | experimental SU(2) × momentum layer DMRG and chained BLAS/C contraction engines |

## Triplet source measurement

Measure a position-defined spin rule against the whole lowest triplet level on a kagome torus:

```bash
python src/edc_triplet_source.py 2,0,0,2 explore/kagome_gap/torus/tsource/rules/site_up.json out=source12.json device=gpu
```

Rules are JSON files in `explore/kagome_gap/torus/tsource/rules/`; `check_small.py` and `compare.py` beside them are the independent checks.

### SU(2) state measurements

On a GPU node, `python src/edc_su2_sym.py STATE.pkl out=sym.json device=gpu energy=1 ops=T,P`
measures half-period translation, reflection, class weights and T-projected energies directly
in the saved `(2j,k)` multiplet representation. Run the 24-site reference check
(`explore/kagome_gap/torus/su2sym/check24.py`) before measuring production states.

## GPU DMRG on kagome cylinders

Install the GPU dependencies with `python -m pip install '.[gpu]'` on a CUDA 12 system.
From the repository root, run the fixed-rule GPU solver and its small-cylinder check:

```sh
OPENBLAS_NUM_THREADS=1 python bench/dmrg/gpu/check_small.py check.json gpu3
OPENBLAS_NUM_THREADS=1 python bench/dmrg/gpu/bench60.py 1200 gpu3 30 0 energy.json
```

Use `gpu3s` to benchmark the optional block factorisation selector. The `edc` model-file
DMRG command uses the CPU backend. The following commands profile CuPy allocations and
measure magnetisation and bond energies on a five-ring YC8 cylinder:

```sh
python bench/dmrg/gpu/mem_profile.py 5 4 2400 28 3 mem.json
python explore/kagome_gap/kg_run.py . 5 4 800 yc8.json sz=0,1
```

Memory profiling changes execution time. Use a separate run for timing.

### Saved states and further states of one sector

`edc_dmrg_state` writes a DMRG state (every layer tensor with the labels and sector sizes of every bond) to one file
and reads it back into the CPU engine or a GPU back end. `edc_dmrg_excited` finds further states of the same
(S_z, momentum) sector as the lowest state of H + w sum |earlier state><earlier state|, with the earlier states taken
from files or from engines in memory:

```python
import edc_dmrg as ed, edc_dmrg_state as st, edc_dmrg_excited as ex
model = ed.Model(ed.kagome_cylinder(2, 3, tail=True))
E0, eng, info = ed.ground_state(model, 256, nup=9, K=0)
st.save_state(eng, "state0.npz", D=256)
second = ex.excited(ed.DMRG)(model, 9, 0, seed=1)
second.orthogonal_to("state0.npz", weight=4.0)
for alpha in ed.ALPHAS:
    second.sweep(256, alpha, 3e-5 if alpha > 0 else 1e-6)
print(second.last["E"], second.last["overlaps"])      # <psi|H|psi> and the overlap with the stored state
```

The checks compare with exact diagonalisation on small cylinders: every state is written as a vector on the spins
(`edc_dmrg_vector`) and measured with the Hamiltonian of the bond list. The first two run on a CPU; `gpu3r` selects the
GPU back end with a record of every layer solve (`edc_dmrg_gpu3r`).

```sh
python tests/test_dmrg_states.py
python bench/dmrg/gpu/check_state.py host
python bench/dmrg/gpu/check_excited.py 3 3 0 13 1 1000 3 4 host     # 24 spins, two lowest levels 0.00067 apart
python bench/dmrg/gpu/check_excited.py 3 3 0 13 1 1000 3 4 gpu3r
```
Use `gpu3g` with `bench/dmrg/gpu/bench60.py` to run grouped cuBLAS products.
`edc_dmrg_gpu3gr.DMRGGPU3gr` also records each local solve and releases unused CuPy pool blocks after each sweep.
For orthogonal-state runs, `excited(base, host_stored=True)` keeps reference tensors on the host and transfers them one layer at a time.

`edc_dmrg_mirror` exchanges the ends of compatible cylinders. `edc_dmrg_combine` builds the overlap and Hamiltonian matrices of saved states and computes the Ritz energies in their span. Run the CPU checks with

```bash
python tests/test_dmrg_mirror.py
python tests/test_dmrg_grouped_states.py
python bench/dmrg/gpu/ritz_check.py host
```

The experimental total-spin and momentum implementation is in `explore/dmrg/`. Run `python explore/dmrg/su2_gemm_check.py` to check the chained BLAS contractions against exact energies.

## Running

macOS: Python 3.12 with numpy and scipy; clang from the Command Line Tools; the OpenMP runtime in `src/edc_vendor/` is loaded
automatically. Linux: gcc with `-fopenmp`; CuPy (`cupy-cuda12x[ctk]`) for the GPU engines. Compiled libraries are
cached in `~/.cache/edc` (override with `EDC_CACHE`).

```bash
python tests/test_edc.py
```

```bash
python bench/ed/e2e_edc.py square:4x8:sym 8
```

```bash
edc examples/square4x4_j1j2.edc
```

## Automatic layout and execution-planning exploration

The [complete research report](../benchmarks/results/2026-11-29_automatic-layout/README.md) records the implementation, CPU measurements,
independent numerical checks, negative results, memory costs, and reproduction commands. Raw timing samples and
exact communication counts are retained beside it. The existing layout-selection and DMRG defaults are unchanged.

To try measured CPU layout selection:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 edc examples/kagome24_auto_layout.edc
```

Add `layout_policy=estimated` or `layout_policy=measured` to a supported `solve engine=layout device=cpu` command.
`layout_memory_mib` screens construction plus reserved vectors; it is not a whole-job memory limit. Measured
selection pays for candidate construction and timing, so reuse is important. The current selector supports CPU
table/table layouts only. CPU `LayoutEngine.batched(R)` fuses mapping/transition work for multiple vectors and
reports its additional workspace. The GPU batch implementation is unchanged; none of this exploration's new
timings are GPU measurements.

For a fixed layout, `edc_batch_plan.choose_batched(engine, R)` can choose between fused execution and the
native serial wrapper. The best strategy can change after changing the site partition. Its pilot cost and
buffer budgets are explicit, and a retune invalidates the old timing evidence while preserving numerical
correctness. `edc_glayout_native.native_matvec(engine)` provides the native wrapper for ordinary Lanczos.

### Joint selection for ordinary ED, with optional choice reuse

The [second-round report](../benchmarks/results/2026-11-29_joint-execution/README.md) follows the ordinary scalar solver all the way
through setup, selection and repeated solves. `edc_execution.choose_execution(...)` crosses each admitted
layout with the original and native scalar implementations. It minimizes setup plus an expected number of
products, while reporting all search and final-build costs separately. The existing solver defaults remain.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 edc examples/kagome24_joint_execution.edc
```

The example uses `execution_policy=measured` and an explicit `execution_cache` path. On first use it measures
the candidates; later matching invocations validate the cached decision and build one fresh engine. The
JSON stores a choice and historical timings, not basis arrays or executable code. Exact couplings, sector,
symmetry, selection options, relevant sources, compiler/CPU identity, affinity and declared thread settings
are part of the key. A cache hit is labelled as historical calibration, and all current memory/index checks
still run. One file holds one choice; use distinct paths to retain multiple sectors. This choice cache is
separate from the existing compiled-library cache controlled by `EDC_CACHE`.

`execution_policy` is mutually exclusive with `layout_policy`. Joint selection currently supports CPU
table/table layouts. `expected_products` is a work estimate, and `layout_memory_mib` is a construction and
reserved-workspace screen, not an operating-system memory cap. Supported symmetry-preserving retunes remain
valid but make the old timing and construction admission stale. The new installed dispatch rejects retunes
that break the selected symmetry group before changing the engine.

Measured search can cost more than it saves: in the tested eight-solve workload, the simpler estimated-layout
policy still won on total wall time. Choice reuse removes repeated pilot work, but the initial selection cost
must be paid and recorded. Raw observations, numerical residuals, exact timing scopes and the DMRG result are
included in the second-round report.

For the independent DMRG experiment, add `vector_ops=streamed` to a DMRG solve or pass it to
`edc_dmrg.ground_state(...)`. The default is `vector_ops=numpy`. The tested D384 result is a small exploratory
gain with variable timings, so it is retained as an opt-in implementation rather than a general speed claim.
