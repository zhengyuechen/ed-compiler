# ed-compiler

An operator compiler for exact diagonalisation. A model is written as terms on sites; the compiler finds the structure
of the bond list (families of bonds that act as a few shift-and-mask operations on the bit string), of the symmetry
group and of the Hilbert space, emits specialised C/OpenMP or CUDA code at run time, compiles it and drives a Lanczos
iteration with it.

## Contents

| File | What |
|---|---|
| `edc.py` | spin-1/2 models (exchange, zz, field, any bonds), Sz sectors, site-permutation groups at momentum zero; matrix-free, row-blocked and stored kernels; autotune; C/OpenMP |
| `edc_k.py` | translation symmetry at any momentum (complex), C/OpenMP |
| `edc_gpu.py` | CUDA versions: table engine (setup on the GPU), any momentum, memory-lean engines (bitmap rank, representatives on the fly), rectangle space groups |
| `edc_lattice.py` | square-lattice clusters with any periodic vectors (tilted included), point groups, momenta, 1D irreps, J1-J2 models |
| `edc_gpu_lean.py` | memory-lean GPU engine for any cluster and sector (momentum, 1D irrep, spin flip), table-based representative search, two-vector Lanczos, compiled observables |
| `edc_lattices.py` | triangular, honeycomb, kagome (and square) clusters; point groups C4v/C6v; all 1D irreps of any little group |
| `edc_sub.py` | spin engine with sublattice-table representatives and a compact index; C/OpenMP and CUDA; several GPUs of one node; other symmetric operators on the same tables (`operator`) |
| `edc_measure.py` | spin structure factor S(Q), M²(Q) of a sector's ground state on any lattice (Cartesian positions, star of Q) |
| `edc_cli.py`, `examples/` | plain-text model description (`lattice`, `model`, `couplings`, `bond`, `sector [all]`, `solve`, `measure`) for all lattices and engines |
| `edc_family.py` | H_A + λ H_B at many λ in one pass (parameter scans) |
| `edc_layout3.py` | kagome, nearest-neighbour Heisenberg, sector k = 0 / trivial irrep / spin-flip even on clusters with inversion only: one product through three layouts of the vector (the spectator sublattice of each bond family is fixed first); `solve engine=layout3`; 2.3 times the on-the-fly sub engine on one H100 at 36 sites |
| `edc_glayout.py` | spin-1/2 models on kagome, triangular and square clusters, any symmetry block (momentum, 1D irrep, spin flip, any S_z; XXZ, further-neighbour bonds): the product through layouts of the vector. The sites are split into parts that the group permutes (three sublattices, or the four sublattices of a 2 x 2 cell); the bonds of a pair of parts act as one operator on every column of the remaining (spectator) parts, and the result is folded back with one lookup per pair of the orbit. `solve engine=layout`; C/OpenMP and CUDA; same interface as `edc_sub.SubEngine`. One H100, 36 to 40 sites: 3 to 37 times the on-the-fly sub engine, as fast as its stored connectivity with a fifth of the memory; with less device memory it stores fewer tables (`fold=`, `expand=`) |
| `edc_autolayout.py` | optional CPU partition discovery and selection; exact symbolic dimensions/layout counts, construction-memory screening, heuristic or measured selection, explicit tuning cost |
| `edc_execution.py`, `edc_execution_cache.py` | opt-in joint layout and scalar-kernel selection for ordinary ED; explicit setup/pilot costs, memory admission, and validated cross-process JSON choice reuse |
| `edc_glayout_native.py`, `edc_batch_plan.py` | opt-in native scalar/batch orchestration and measured native-versus-fused batch selection; explicit pilot/workspace budgets, live-retune-safe products |
| `edc_layout_shards.py` | experimental single-process reference for spectator-column sharding; exact gather/reduce payload counts for a defined protocol, with work-balance tradeoffs |
| `edc_dmrg_contract.py` | optional immutable DMRG plan cache and sparse slab schedules; `contraction=baseline`, `cached`, or `planned` |
| `edc_dmrg.py` | cylinder DMRG; optional `vector_ops=streamed` avoids large temporary products in FP64 Krylov updates while retaining projection order and convergence controls |
| `edc_hubbard.py`, `edc_hubbard_gpu.py` | Fermi-Hubbard with fixed N↑, N↓, species-product kernel |
| `edc_hubbard_sym.py` | Fermi-Hubbard with translations, point group (1D irreps), any momentum and spin flip; representatives found species by species; one generated source for C/OpenMP and CUDA |
| `test_*.py`, `check_dispersion.py` | correctness checks (exact values, dense diagonalisation, independent projected Lanczos) |
| `bench/` | benchmark drivers (edc, XDiag, QuSpin), figure scripts |
| `vendor/libomp` | OpenMP runtime used on macOS (Homebrew bottle 23.1.6) |

## Running

macOS: Python 3.12 with numpy and scipy; clang from the Command Line Tools; the OpenMP runtime in `vendor/` is loaded
automatically. Linux: gcc with `-fopenmp`; CuPy (`cupy-cuda12x[ctk]`) for the GPU engines. Compiled libraries are
cached in `~/.cache/edc` (override with `EDC_CACHE`).

```bash
python test_edc.py
```

```bash
python bench/e2e_edc.py square:4x8:sym 8
```

```bash
python edc_cli.py examples/square4x4_j1j2.edc
```

## Automatic layout and execution-planning exploration

The [complete research report](research/automatic_layout/REPORT.md) records the implementation, CPU measurements,
independent numerical checks, negative results, memory costs, and reproduction commands. Raw timing samples and
exact communication counts are retained beside it. The existing layout-selection and DMRG defaults are unchanged.

To try measured CPU layout selection:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python edc_cli.py examples/kagome24_auto_layout.edc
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

The [second-round report](research/joint_execution/REPORT.md) follows the ordinary scalar solver all the way
through setup, selection and repeated solves. `edc_execution.choose_execution(...)` crosses each admitted
layout with the original and native scalar implementations. It minimizes setup plus an expected number of
products, while reporting all search and final-build costs separately. The existing solver defaults remain.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python edc_cli.py examples/kagome24_joint_execution.edc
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
